import os
import io
import csv
import shutil
from datetime import datetime, timedelta
from typing import Literal
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ExifTags
from pydantic import BaseModel
from tqdm import tqdm
import reverse_geocoder as rg
import ollama

# Opcjonalna obsługa plików HEIC (np. z iPhone'a)
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# --- KONFIGURACJA WYDAJNOŚCI ---
INPUT_DIR = "input_photos"
OUTPUT_DIR = "sorted_photos"
MODEL_NAME = "qwen2.5vl:7b"
SESSION_GAP_HOURS = 3

# Ustaw 1 przy OLLAMA_NUM_PARALLEL=1 (bezpiecznie dla pamięci iGPU), lub 2 przy OLLAMA_NUM_PARALLEL=2
GPU_WORKERS = 1
# Liczba wątków CPU do odczytu EXIF, skalowania obrazów i warstw CPU w Ollamie
CPU_WORKERS = os.cpu_count() or 4

POLISH_MONTHS = {
    1: "01_Styczen", 2: "02_Luty", 3: "03_Marzec", 4: "04_Kwiecien",
    5: "05_Maj", 6: "06_Czerwiec", 7: "07_Lipiec", 8: "08_Sierpien",
    9: "09_Wrzesien", 10: "10_Pazdziernik", 11: "11_Listopad", 12: "12_Grudzien"
}

class SessionClassification(BaseModel):
    typ_sesji: Literal[
        "Dokumenty_i_Paragony",
        "Plaza_i_Woda",
        "Gory_i_Przyroda",
        "Zwiedzanie_i_Miasto",
        "Jedzenie_i_Restauracje",
        "Podroz_i_Transport",
        "Spotkania_i_Portrety"
    ]
    nazwa_wydarzenia: str
    co_widac: str

SYSTEM_PROMPT = """Jesteś precyzyjnym fotoedytorem porządkującym album z wakacji.
Otrzymujesz 1 do 3 reprezentatywnych zdjęć z JEDNEJ sesji (zrobionych w tym samym czasie) oraz dane o lokalizacji GPS.

ZADANIE:
1. Określ główny temat całej sesji (wybierz jeden z dostępnych typów).
2. Wymyśl krótką, naturalną polską nazwę folderu (2-4 słowa, bez znaków specjalnych), np. "Wycieczka w góry", "Zwiedzanie centrum", "Obiad nad morzem".
3. Jeśli podano miasto/kraj z GPS i pasuje do zdjęć, możesz dodać je po myślniku (np. "Zwiedzanie - Rzym", "Plaża - Sopot"). Jeśli brak GPS lub to mała nieznana wieś, NIE zgaduj nazwy miasta!

ZASADY PRIORYTETÓW:
- Jeśli zdjęcia przedstawiają paragony, bilety, rozkłady jazdy lub skany kartek -> wybierz "Dokumenty_i_Paragony".
- Jeśli ludzie stoją na tle zabytków, miasta, gór lub plaży -> wybierz kategorię MIEJSCA ("Zwiedzanie_i_Miasto", "Gory_i_Przyroda", "Plaza_i_Woda"), a NIE "Spotkania_i_Portrety".
- Wybierz "Spotkania_i_Portrety" tylko dla bliskich selfie lub spotkań w domu/ogrodzie bez kontekstu turystycznego."""

# --- FUNKCJE POMOCNICZE (CPU) ---

def _convert_to_degrees(value):
    """Konwertuje współrzędne GPS z EXIF (stopnie, minuty, sekundy) na stopnie dziesiętne."""
    return float(value[0]) + (float(value[1]) / 60.0) + (float(value[2]) / 3600.0)

def extract_exif_info(file_path):
    """Wyciąga datę, współrzędne GPS oraz wykrywa zrzuty ekranu (wielowątkowo na CPU)."""
    dt = None
    gps_coords = None
    has_camera_make = False

    try:
        with Image.open(file_path) as img:
            exif_raw = img._getexif()
            if exif_raw:
                exif = {ExifTags.TAGS.get(k, k): v for k, v in exif_raw.items()}
                if "Make" in exif or "Model" in exif:
                    has_camera_make = True

                for date_tag in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
                    if date_tag in exif:
                        try:
                            dt = datetime.strptime(str(exif[date_tag]).strip(), "%Y:%m:%d %H:%M:%S")
                            break
                        except ValueError:
                            pass

                if "GPSInfo" in exif:
                    gps_info = {ExifTags.GPSTAGS.get(k, k): v for k, v in exif["GPSInfo"].items()}
                    if "GPSLatitude" in gps_info and "GPSLongitude" in gps_info:
                        lat = _convert_to_degrees(gps_info["GPSLatitude"])
                        if gps_info.get("GPSLatitudeRef") == "S":
                            lat = -lat
                        lon = _convert_to_degrees(gps_info["GPSLongitude"])
                        if gps_info.get("GPSLongitudeRef") == "W":
                            lon = -lon
                        gps_coords = (lat, lon)
    except Exception:
        pass

    if dt is None:
        dt = datetime.fromtimestamp(os.path.getmtime(file_path))

    fname_lower = os.path.basename(file_path).lower()
    is_screenshot = (
        "screenshot" in fname_lower
        or "zrzut" in fname_lower
        or (fname_lower.endswith(".png") and not has_camera_make)
    )

    return {"path": file_path, "dt": dt, "gps": gps_coords, "is_ss": is_screenshot}

def get_location_name(coords_list):
    """Zamienia współrzędne GPS sesji na nazwę miejscowości i kod kraju."""
    valid = [c for c in coords_list if c is not None]
    if not valid:
        return "Brak danych GPS"
    lat, lon = valid[len(valid) // 2]
    res = rg.search((lat, lon), mode=1)
    if res:
        return f"{res[0].get('name', '')} ({res[0].get('cc', '')})"
    return "Brak danych GPS"

def prepare_image_bytes(file_path, max_size=448):
    """Skaluje obraz na CPU i kompresuje do JPEG w pamięci przed wysłaniem do VLM."""
    with Image.open(file_path) as img:
        img_copy = img.convert("RGB")
        img_copy.thumbnail((max_size, max_size))
        buf = io.BytesIO()
        img_copy.save(buf, format="JPEG", quality=75)
        return buf.getvalue()

def sanitize_folder_name(name):
    """Usuwa znaki niedozwolone w nazwach folderów na Windowsie."""
    for ch in '<>:"/\\|?*':
        name = name.replace(ch, "")
    return name.strip().strip(".")

def select_sample_paths(session):
    """Dobiera 1-3 zdjęcia reprezentatywne w zależności od długości sesji."""
    n = len(session)
    if n <= 5:
        return [session[n // 2]["path"]]
    if n <= 15:
        return [session[0]["path"], session[n // 2]["path"]]
    return [session[0]["path"], session[n // 2]["path"], session[-1]["path"]]

def copy_single_file(args):
    """Kopiuje pojedynczy plik z zachowaniem oryginalnej nazwy i zwraca wiersz raportu."""
    src_path, target_dir, session_dt_str, location_str, event_type, reason = args
    orig_name = os.path.basename(src_path)
    dest_path = os.path.join(target_dir, orig_name)
    if os.path.exists(dest_path):
        base, ext = os.path.splitext(orig_name)
        dest_path = os.path.join(target_dir, f"{base}_kopia{ext}")
    shutil.copy2(src_path, dest_path)
    return [orig_name, session_dt_str, location_str, event_type, target_dir, reason]

# --- ANALIZA SESJI (PRZYGOTOWANIE CPU -> WNIOSKOWANIE GPU) ---

def process_single_session(session):
    """Przygotowuje obrazy na CPU, klasyfikuje sesję na GPU (Ollama) i kopiuje pliki."""
    session_dt = session[0]["dt"]
    session_dt_str = session_dt.strftime("%Y-%m-%d %H:%M")
    location_str = get_location_name([p["gps"] for p in session])

    sample_paths = select_sample_paths(session)
    images_bytes = [prepare_image_bytes(p, max_size=448) for p in sample_paths]

    user_msg = (
        f"Data sesji: {session_dt_str}\n"
        f"Liczba zdjęć w sesji: {len(session)}\n"
        f"Lokalizacja z GPS: {location_str}\n"
        f"Przeanalizuj załączone zdjęcia reprezentatywne i nazwij to wydarzenie."
    )

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg, "images": images_bytes}
            ],
            format=SessionClassification.model_json_schema(),
            options={
                "temperature": 0.1,
                "num_ctx": 4096,     # Bezpieczny zapas tokenów dla 3 obrazów + prompt + schemat JSON
                "num_predict": 220,  # Zapobiega ucięciu JSON-a w połowie pola co_widac
                "num_thread": CPU_WORKERS
            }
        )
        res = SessionClassification.model_validate_json(response.message.content)
        event_type = res.typ_sesji
        event_name = sanitize_folder_name(res.nazwa_wydarzenia) or event_type
        reason = res.co_widac
    except Exception as e:
        event_type = "Nieklasyfikowane"
        event_name = f"Sesja_{session_dt.strftime('%Y%m%d_%H%M')}"
        reason = f"Błąd: {e}"

    if event_type == "Dokumenty_i_Paragony":
        target_dir = os.path.join(OUTPUT_DIR, "_Dokumenty_i_Paragony")
    else:
        year_str = str(session_dt.year)
        month_str = f"{session_dt.year}_{POLISH_MONTHS[session_dt.month]}"
        day_prefix = session_dt.strftime("%d")
        target_dir = os.path.join(OUTPUT_DIR, year_str, month_str, f"{day_prefix}_{event_name}")

    os.makedirs(target_dir, exist_ok=True)

    copy_tasks = [
        (p["path"], target_dir, session_dt_str, location_str, event_type, reason)
        for p in session
    ]
    with ThreadPoolExecutor(max_workers=min(CPU_WORKERS, len(copy_tasks) or 1)) as io_pool:
        session_report = list(io_pool.map(copy_single_file, copy_tasks))

    return session_report

# --- GŁÓWNY PRZEPŁYW ---

def run_turbo_sort():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    valid_ext = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic")
    files = [os.path.join(INPUT_DIR, f) for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_ext)]

    if not files:
        print(f"Brak zdjęć w '{INPUT_DIR}'.")
        return

    print(f"1/3 Wielowątkowy odczyt EXIF ({CPU_WORKERS} wątków CPU) dla {len(files)} zdjęć...")
    photo_records = []
    screenshots = []

    with ThreadPoolExecutor(max_workers=CPU_WORKERS) as executor:
        results = list(tqdm(executor.map(extract_exif_info, files), total=len(files), desc="Odczyt EXIF"))

    for item in results:
        if item["is_ss"]:
            screenshots.append(item["path"])
        else:
            photo_records.append(item)

    report_rows = []

    if screenshots:
        ss_dir = os.path.join(OUTPUT_DIR, "_Zrzuty_ekranu")
        os.makedirs(ss_dir, exist_ok=True)
        ss_tasks = [
            (s_path, ss_dir, "", "Brak danych GPS", "_Zrzuty_ekranu", "Wykryto zrzut ekranu")
            for s_path in screenshots
        ]
        with ThreadPoolExecutor(max_workers=min(CPU_WORKERS, len(ss_tasks))) as ss_pool:
            report_rows.extend(ss_pool.map(copy_single_file, ss_tasks))
        print(f"   -> Odłożono {len(screenshots)} zrzutów ekranu.")

    photo_records.sort(key=lambda x: x["dt"])
    sessions = []
    current_session = []

    for rec in photo_records:
        if not current_session:
            current_session.append(rec)
        elif (rec["dt"] - current_session[-1]["dt"]) <= timedelta(hours=SESSION_GAP_HOURS):
            current_session.append(rec)
        else:
            sessions.append(current_session)
            current_session = [rec]
    if current_session:
        sessions.append(current_session)

    print(f"2/3 Utworzono {len(sessions)} sesji.")
    print(f"3/3 Równoległa praca CPU ({CPU_WORKERS} wątków) + AI na GPU ({GPU_WORKERS} worker)...")

    with ThreadPoolExecutor(max_workers=GPU_WORKERS) as gpu_pool:
        futures = [gpu_pool.submit(process_single_session, s) for s in sessions]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Przetwarzanie GPU+CPU"):
            report_rows.extend(future.result())

    report_path = os.path.join(OUTPUT_DIR, "raport_sortowania.csv")
    with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Plik", "Data", "GPS", "Kategoria", "Folder_Docelowy", "Co_Widzialo_AI"])
        writer.writerows(report_rows)

    print(f"\nZakończono! Sprawdź '{OUTPUT_DIR}' oraz raport '{report_path}'.")

if __name__ == "__main__":
    run_turbo_sort()