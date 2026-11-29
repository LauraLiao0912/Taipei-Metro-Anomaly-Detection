
from pathlib import Path
from datetime import datetime
import pandas as pd
import requests
from tqdm import tqdm
import hashlib
import time

# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parent

INDEX_FILE = ROOT / "臺北捷運每日分時各站OD流量統計資料.csv"
RAW_DIR = ROOT / "data" / "raw"
LOG_DIR = ROOT / "logs"

RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Download period
START_MONTH = 202401
END_MONTH = 202610

MAX_RETRIES = 3
CHUNK_SIZE = 1024 * 1024

# ==========================================
# 2. Read dataset index
# ==========================================

df = pd.read_csv(
    INDEX_FILE,
    encoding="utf-8-sig"
)

df.columns = df.columns.str.strip()

df["year_month"] = (
    df["西元年"] * 100 + df["月"]
)

df = df[
    df["year_month"].between(
        START_MONTH,
        END_MONTH
    )
].sort_values("year_month")

if df.empty:
    raise ValueError("No months found in the selected period.")

print("=" * 65)
print("Taipei Metro OD Data Downloader")
print("=" * 65)

print(f"Start month: {START_MONTH}")
print(f"End month: {END_MONTH}")
print(f"Total files: {len(df)}")
print(f"Output directory: {RAW_DIR}")
print("=" * 65)

# ==========================================
# 3. File fingerprint
# ==========================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:

        for chunk in iter(
            lambda: f.read(CHUNK_SIZE), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()

# ==========================================
# 4. Download function
# ==========================================

def download_file(session, url, output_path):

    temp_path = output_path.with_suffix(".part")

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            with session.get(
                url,
                stream=True,
                timeout=(30, 120)
            ) as response:

                response.raise_for_status()

                content_type = response.headers.get(
                    "Content-Type", ""
                ).lower()

                if "text/html" in content_type:
                    raise ValueError(
                        "Received HTML instead of CSV."
                    )

                total_size = int(
                    response.headers.get(
                        "Content-Length", 0
                    )
                )

                with open(temp_path, "wb") as f:

                    with tqdm(
                        total=total_size or None,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=output_path.name
                    ) as progress:

                        for chunk in response.iter_content(
                            chunk_size=CHUNK_SIZE
                        ):

                            if chunk:
                                f.write(chunk)
                                progress.update(len(chunk))

                actual_size = temp_path.stat().st_size

                if actual_size == 0:
                    raise IOError("Downloaded file is empty.")

                if (
                    total_size > 0
                    and not response.headers.get(
                        "Content-Encoding"
                    )
                    and actual_size != total_size
                ):
                    raise IOError(
                        "Downloaded file size mismatch."
                    )

            # Rename only after successful download
            temp_path.replace(output_path)

            return "success", ""

        except Exception as e:

            print(
                f"Attempt {attempt}/{MAX_RETRIES} "
                f"failed: {e}"
            )

            if temp_path.exists():
                temp_path.unlink()

            if attempt < MAX_RETRIES:
                time.sleep(5 * attempt)

    return "failed", str(e) if False else "Maximum retries exceeded"

# ==========================================
# 5. Batch download
# ==========================================

session = requests.Session()

session.headers.update({
    "User-Agent": "TaipeiMetroAcademicProject/1.0"
})

download_records = []

total_files = len(df)

for i, (_, row) in enumerate(df.iterrows(), start=1):

    year_month = int(row["year_month"])
    url = str(row["URL"]).strip()

    # Use HTTPS instead of HTTP
    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]

    filename = f"metro_od_{year_month}.csv"
    output_path = RAW_DIR / filename

    print(f"\n[{i}/{total_files}] {year_month}")

    start_time = time.perf_counter()

    if (
        output_path.exists()
        and output_path.stat().st_size > 0
    ):

        print(f"Skipped: {filename}")

        status = "skipped"
        error = ""

    else:

        status, error = download_file(
            session,
            url,
            output_path
        )

    elapsed = time.perf_counter() - start_time

    file_size_mb = 0
    sha256 = ""

    if output_path.exists():

        file_size_mb = (
            output_path.stat().st_size / 1024**2
        )

        sha256 = calculate_sha256(output_path)

    download_records.append({
        "year_month": year_month,
        "filename": filename,
        "source_url": url,
        "status": status,
        "file_size_mb": round(file_size_mb, 2),
        "elapsed_seconds": round(elapsed, 2),
        "sha256": sha256,
        "download_time": datetime.now().isoformat(),
        "error": error
    })

    # Update manifest after each file
    pd.DataFrame(download_records).to_csv(
        LOG_DIR / "download_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    time.sleep(1)

session.close()

# ==========================================
# 6. Download summary
# ==========================================

manifest = pd.DataFrame(download_records)

print("\n" + "=" * 65)
print("Download Summary")
print("=" * 65)

print(f"Total files: {total_files}")
print(
    f"Successful: "
    f"{(manifest['status'] == 'success').sum()}"
)
print(
    f"Skipped: "
    f"{(manifest['status'] == 'skipped').sum()}"
)
print(
    f"Failed: "
    f"{(manifest['status'] == 'failed').sum()}"
)

total_size_gb = manifest["file_size_mb"].sum() / 1024

print(f"Total size: {total_size_gb:.2f} GB")

print("\nMonthly download results:")

print(
    manifest[
        [
            "year_month",
            "status",
            "file_size_mb",
            "elapsed_seconds"
        ]
    ].to_string(index=False)
)

print("\nDownload manifest saved to:")
print(LOG_DIR / "download_manifest.csv")
print("=" * 65)
