import easyocr
import re
import warnings
import cv2
import numpy as np
import sqlite3
import uvicorn

from typing import List
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse


warnings.filterwarnings("ignore")


# =========================
# FASTAPI APP
# =========================

app = FastAPI(
    title="PAN Card OCR API",
    version="2.0.0"
)

DATABASE = "pan_card.db"


# =========================
# DATABASE
# =========================

def db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():

    with db() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS pan_cards (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pan_number TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_pan_data(pan_number, name):

    with db() as conn:

        try:

            row = conn.execute("""
                INSERT INTO pan_cards (pan_number, name)
                VALUES (?, ?)
                RETURNING id, pan_number, name, created_at
            """, (pan_number, name)).fetchone()

            return {
                "saved": True,
                "already_exists": False,
                "record": dict(row)
            }

        except sqlite3.IntegrityError:

            row = conn.execute("""
                SELECT id, pan_number, name, created_at
                FROM pan_cards
                WHERE pan_number = ?
            """, (pan_number,)).fetchone()

            return {
                "saved": False,
                "already_exists": True,
                "record": dict(row) if row else None
            }


def get_all_pan_data():

    with db() as conn:

        rows = conn.execute("""
            SELECT id, pan_number, name, created_at
            FROM pan_cards
            ORDER BY id DESC
        """).fetchall()

        return [dict(row) for row in rows]


def get_pan_by_id(record_id):

    with db() as conn:

        row = conn.execute("""
            SELECT id, pan_number, name, created_at
            FROM pan_cards
            WHERE id = ?
        """, (record_id,)).fetchone()

        return dict(row) if row else None


def delete_pan_by_id(record_id):

    with db() as conn:

        cursor = conn.execute(
            "DELETE FROM pan_cards WHERE id = ?",
            (record_id,)
        )

        return cursor.rowcount


init_database()


# =========================
# OCR
# =========================

print("Loading EasyOCR...")

import easyocr

reader = None

def get_reader():
    global reader

    if reader is None:
        reader = easyocr.Reader(
            ["en"],
            gpu=False,
            verbose=False
        )

    return reader

print("EasyOCR Loaded")


# =========================
# TEXT CLEANING
# =========================

def clean(text):

    return re.sub(
        r"[^A-Za-z0-9]",
        "",
        text
    ).upper()


# =========================
# PAN CORRECTION
# =========================

def correct_pan(text):

    text = clean(text)

    if len(text) != 10:
        return ""

    letter_map = str.maketrans(
        "012568",
        "OIZSGB"
    )

    first = text[:5].translate(letter_map)

    middle = text[5:9].translate(
        str.maketrans({
            "O": "0",
            "Q": "0",
            "D": "0",
            "I": "1",
            "L": "1",
            "Z": "2",
            "S": "5",
            "G": "6",
            "B": "8"
        })
    )

    last = text[9].translate(letter_map)

    pan = first + middle + last

    return (
        pan
        if re.fullmatch(
            r"[A-Z]{5}[0-9]{4}[A-Z]",
            pan
        )
        else ""
    )


# =========================
# FIND PAN
# =========================

def find_pan(texts):

    # Exact PAN
    for text in texts:

        value = clean(text)

        if re.fullmatch(
            r"[A-Z]{5}[0-9]{4}[A-Z]",
            value
        ):
            return value


    # PAN inside larger text
    for text in texts:

        value = clean(text)

        for match in re.findall(
            r"[A-Z0-9]{10}",
            value
        ):

            pan = correct_pan(match)

            if pan:
                return pan


    # PAN near PAN-related words
    keywords = [
        "permanent account",
        "account number",
        "permanent",
        "pan"
    ]

    for i, text in enumerate(texts):

        if any(
            word in text.lower()
            for word in keywords
        ):

            pan = correct_pan(text)

            if pan:
                return pan

            for next_text in texts[
                i + 1:min(i + 5, len(texts))
            ]:

                pan = correct_pan(next_text)

                if pan:
                    return pan


    return ""


# =========================
# NAME EXTRACTION
# =========================

def clean_name(text):

    text = re.sub(
        r"[^A-Za-z ]",
        " ",
        text
    )

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def valid_name(text):

    text = clean_name(text)

    return (
        len(text.split()) >= 2
        and len(text) >= 5
    )


def find_name(texts):

    ignore = [
        "income tax",
        "income",
        "tax department",
        "government",
        "govt",
        "india",
        "permanent account",
        "account number",
        "signature",
        "date of birth",
        "father",
        "father's",
        "name",
        "department",
        "permanent",
        "pan card",
        "account"
    ]

    candidates = []


    # Name after "Name"
    for i, text in enumerate(texts):

        lower = text.lower().strip()

        if (
            lower in ("name", "name:")
            or lower.startswith("name:")
        ):

            if i + 1 < len(texts):

                candidate = clean_name(
                    texts[i + 1]
                )

                if valid_name(candidate):

                    candidates.append(candidate)


    # General candidates
    for text in texts:

        candidate = clean_name(text)

        if not valid_name(candidate):
            continue

        lower = candidate.lower()

        if any(
            word in lower
            for word in ignore
        ):
            continue

        if re.search(r"\d", text):
            continue

        candidates.append(candidate)


    # Remove duplicates
    unique = []

    for candidate in candidates:

        if candidate.lower() not in {
            x.lower() for x in unique
        }:

            unique.append(candidate)


    return unique[0] if unique else ""


# =========================
# PROCESS ONE PAN IMAGE
# =========================

async def process_pan_image(file):

    result_data = {
        "file_name": file.filename
    }


    # Validate filename
    if not file.filename:

        result_data.update({
            "status": "failure",
            "message": "PAN image is required"
        })

        return result_data


    # Allowed extensions
    allowed = (
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    )


    if not file.filename.lower().endswith(allowed):

        result_data.update({
            "status": "failure",
            "message": (
                "Only JPG, JPEG, PNG and WEBP "
                "images are allowed"
            )
        })

        return result_data


    # Read image
    image_bytes = await file.read()


    if not image_bytes:

        result_data.update({
            "status": "failure",
            "message": "Empty image file"
        })

        return result_data


    # Convert image
    image = cv2.imdecode(
        np.frombuffer(
            image_bytes,
            np.uint8
        ),
        cv2.IMREAD_COLOR
    )


    if image is None:

        result_data.update({
            "status": "failure",
            "message": "Invalid image"
        })

        return result_data


    print(
        f"\nProcessing: {file.filename}"
    )


    # OCR
    ocr_result = reader.readtext(image)


    texts = [
        item[1].strip()
        for item in ocr_result
        if item[1].strip()
    ]


    print(
        "OCR Text:",
        texts
    )


    # Extract PAN
    pan_number = find_pan(texts)


    # Extract name
    name = find_name(texts)


    print(
        "PAN Number:",
        pan_number
    )

    print(
        "Name:",
        name
    )


    # PAN not found
    if not pan_number:

        result_data.update({
            "status": "failure",
            "message": (
                "PAN number could not be extracted"
            )
        })

        return result_data


    # Name not found
    if not name:

        result_data.update({
            "status": "failure",
            "message": (
                "Name could not be extracted"
            )
        })

        return result_data


    # Save to database
    save_result = save_pan_data(
        pan_number,
        name
    )


    # Already exists
    if save_result["already_exists"]:

        result_data.update({
            "status": "success",
            "message": (
                "PAN already exists in database"
            ),
            "data": save_result["record"]
        })

        return result_data


    # New PAN saved
    result_data.update({
        "status": "success",
        "message": (
            "PAN data saved successfully"
        ),
        "data": save_result["record"]
    })


    return result_data


# =========================
# EXTRACT PAN
# =========================

@app.get("/test-ocr")
def test_ocr():
    try:
        reader = get_reader()

        return {
            "status": "success",
            "message": "EasyOCR loaded successfully"
        }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }

@app.post("/extract-pan")
async def extract_pan(
    files: List[UploadFile] = File(...)
):

    try:

        results = []


        # Process every uploaded image
        for file in files:

            result = await process_pan_image(
                file
            )

            results.append(result)


        # Count successful results
        success_count = sum(
            1
            for result in results
            if result["status"] == "success"
        )


        # Count failed results
        failure_count = len(results) - success_count


        return {
            "status": "success",
            "total_files": len(results),
            "successful": success_count,
            "failed": failure_count,
            "data": results
        }


    except Exception as e:

        print(
            "ERROR:",
            str(e)
        )

        return JSONResponse(
            status_code=500,
            content={
                "status": "failure",
                "message": str(e)
            }
        )


# =========================
# RECORD APIs
# =========================

@app.get("/pan-records")
def get_pan_records():

    try:

        records = get_all_pan_data()

        return {
            "status": "success",
            "count": len(records),
            "data": records
        }


    except Exception as e:

        return JSONResponse(
            status_code=500,
            content={
                "status": "failure",
                "message": str(e)
            }
        )


@app.get("/pan-records/{record_id}")
def get_single_pan_record(
    record_id: int
):

    try:

        record = get_pan_by_id(
            record_id
        )


        if not record:

            return JSONResponse(
                status_code=404,
                content={
                    "status": "failure",
                    "message": "Record not found"
                }
            )


        return {
            "status": "success",
            "data": record
        }


    except Exception as e:

        return JSONResponse(
            status_code=500,
            content={
                "status": "failure",
                "message": str(e)
            }
        )


@app.delete("/pan-records/{record_id}")
def delete_pan_record(
    record_id: int
):

    try:

        deleted = delete_pan_by_id(
            record_id
        )


        if not deleted:

            return JSONResponse(
                status_code=404,
                content={
                    "status": "failure",
                    "message": "Record not found"
                }
            )


        return {
            "status": "success",
            "message": (
                "Record deleted successfully"
            ),
            "id": record_id
        }


    except Exception as e:

        return JSONResponse(
            status_code=500,
            content={
                "status": "failure",
                "message": str(e)
            }
        )


# =========================
# HOME
# =========================

@app.get("/")
def home():

    return {
        "message": (
            "PAN Card OCR API is running"
        ),
        "docs": "/docs",
        "extract_endpoint": "/extract-pan",
        "records_endpoint": "/pan-records"
    }


# =========================
# START
# =========================

# if __name__ == "__main__":

#     uvicorn.run(
#         app,
#         host="127.0.0.1",
#         port=8000
#     )

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
