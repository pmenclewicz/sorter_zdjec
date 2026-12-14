import os
import io
import csv
import shutil
from datetime import datetime, timedelta
from typing import Literal
from concurrent.futures import ThreadPoolExecutor, as_completed
import streamlit as st
from PIL import Image, ExifTags
from pydantic import BaseModel
import reverse_geocoder as rg
import ollama

# Opcjonalna obsługa plików HEIC (np. z iPhone'a)
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

st.set_page_config(page_title="Sorter Wakacyjny AI (Qwen2.5-VL)", page_icon="🧠", layout="wide")

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic")
CPU_THREADS = os.cpu_count() or 4

CATEGORIES_LIST = [
    "Dokumenty_i_Paragony",
    "Plaza_i_Woda",
    "Gory_i_Przyroda",
    "Zwiedzanie_i_Miasto",
    "Jedzenie_i_Restauracje",
    "Podroz_i_Transport",
    "Spotkania_i_Portrety",
]

DEFAULT_CATEGORY_DESCRIPTIONS = (
    "Dokumenty_i_Paragony: paragony, faktury, bilety, rozkłady jazdy, potwierdzenia rezerwacji, kartki lub notatki\n"
    "Plaza_i_Woda: plaża, morze, jezioro, kąpiel, sporty wodne, wybrzeże\n"
    "Gory_i_Przyroda: góry, szlaki, las, przyroda, widoki naturalne\n"
    "Zwiedzanie_i_Miasto: zabytki, architektura, ulice, muzea, spacery po mieście\n"
    "Jedzenie_i_Restauracje: posiłki, restauracje, kawiarnie, deser, napoje\n"
    "Podroz_i_Transport: przejazd samochodem, pociągiem, samolotem, dworce, lotniska, trasa\n"
    "Spotkania_i_Portrety: bliskie selfie, portrety lub spotkania bez kontekstu turystycznego/miejsca"
)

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

# --- FUNKCJE POMOCNICZE (CPU) ---

def _convert_to_degrees(value):
    """Konwertuje współrzędne GPS z EXIF (stopnie, minuty, sekundy) na stopnie dziesiętne."""
    return float(value[0]) + (float(value[1]) / 60.0) + (float(value[2]) / 3600.0)

def get_image_files(folder_path):
    """Zwraca listę ścieżek do plików graficznych w podanym folderze."""
    if not os.path.exists(folder_path):
        return []
    return [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(VALID_EXTENSIONS)
    ]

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
    name = " ".join(name.split()).strip().strip(".")
    return name[:80].rstrip() or "Wydarzenie"

def select_sample_paths(session):
    """Dobiera 1-3 zdjęcia reprezentatywne w zależności od długości sesji."""
    n = len(session)
    if n <= 5:
        return [session[n // 2]["path"]]
    if n <= 15:
        return [session[0]["path"], session[n // 2]["path"]]
    return [session[0]["path"], session[n // 2]["path"], session[-1]["path"]]

def build_sessions(photo_records, gap_hours):
    """Łączy posortowane chronologicznie zdjęcia w sesje czasowe."""
    ordered = sorted(photo_records, key=lambda x: x["dt"])
    sessions = []
    current = []
    for rec in ordered:
        if not current:
            current.append(rec)
        elif (rec["dt"] - current[-1]["dt"]) <= timedelta(hours=gap_hours):
            current.append(rec)
        else:
            sessions.append(current)
            current = [rec]
    if current:
        sessions.append(current)
    return sessions

# --- ANALIZA SESJI (PRZYGOTOWANIE CPU -> WNIOSKOWANIE GPU) ---

def classify_session_with_vlm(session, model_name, extra_rules=""):
    """Przygotowuje dane sesji na CPU i wysyła zapytanie do modelu wizyjnego w Ollamie (GPU)."""
    session_dt = session[0]["dt"]
    location_str = get_location_name([p["gps"] for p in session])
    sample_paths = select_sample_paths(session)
    images_bytes = [prepare_image_bytes(p, max_size=448) for p in sample_paths]

    prompt_system = SYSTEM_PROMPT
    if extra_rules.strip():
        prompt_system = f"{SYSTEM_PROMPT}\n\nDODATKOWE OPISY KATEGORII:\n{extra_rules.strip()}"

    user_msg = (
        f"Data sesji: {session_dt.strftime('%Y-%m-%d %H:%M')}\n"
        f"Liczba zdjęć w sesji: {len(session)}\n"
        f"Lokalizacja z GPS: {location_str}\n"
        f"Przeanalizuj załączone zdjęcia reprezentatywne i nazwij to wydarzenie."
    )

    response = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": prompt_system},
            {"role": "user", "content": user_msg, "images": images_bytes}
        ],
        format=SessionClassification.model_json_schema(),
        options={
            "temperature": 0.1,
            "num_ctx": 4096,     # Bezpieczny zapas tokenów dla 3 obrazów + prompt + schemat JSON
            "num_predict": 220,  # Zapobiega ucięciu JSON-a w połowie pola co_widac
            "num_thread": CPU_THREADS
        }
    )

    res = SessionClassification.model_validate_json(response.message.content)
    event_name = sanitize_folder_name(res.nazwa_wydarzenia) or res.typ_sesji
    return res.typ_sesji, event_name, res.co_widac, location_str, sample_paths

def resolve_target_dir(output_dir, event_type, event_name, session_dt):
    """Buduje ścieżkę docelową dla dokumentów lub dla wydarzenia w strukturze Rok/Miesiac/DD_Wydarzenie."""
    if event_type == "Dokumenty_i_Paragony":
        return os.path.join(output_dir, "_Dokumenty_i_Paragony")
    year_str = str(session_dt.year)
    month_str = f"{session_dt.year}_{POLISH_MONTHS[session_dt.month]}"
    day_prefix = session_dt.strftime("%d")
    return os.path.join(output_dir, year_str, month_str, f"{day_prefix}_{event_name}")

def transfer_file(src_path, target_dir, move_files=False):
    """Kopiuje lub przenosi plik z zachowaniem oryginalnej nazwy."""
    os.makedirs(target_dir, exist_ok=True)
    orig_name = os.path.basename(src_path)
    dest_path = os.path.join(target_dir, orig_name)
    if os.path.exists(dest_path):
        base, ext = os.path.splitext(orig_name)
        dest_path = os.path.join(target_dir, f"{base}_kopia{ext}")
    if move_files:
        shutil.move(src_path, dest_path)
    else:
        shutil.copy2(src_path, dest_path)
    return orig_name, dest_path

# --- INTERFEJS STREAMLIT ---

st.sidebar.header("⚙️ Ustawienia Qwen2.5-VL (Ollama)")
model_name = st.sidebar.selectbox(
    "Model wizyjny:",
    ["qwen2.5vl:7b"],
    index=0,
    help="Upewnij się, że model jest pobrany w Ollamie (ollama pull qwen2.5vl:7b)"
)
session_gap_hours = st.sidebar.slider("Odstęp między sesjami (godz.):", min_value=1, max_value=12, value=3)
gpu_workers = st.sidebar.selectbox("Równoległe sesje (GPU_WORKERS):", [1, 2], index=0)

st.title("🧠 Sorter Zdjęć Wakacyjnych (Qwen2.5-VL — Sesje + GPS)")
st.caption("Grupuje zdjęcia w sesje czasowe, czyta GPS z EXIF, zachowuje oryginalne nazwy plików i zapisuje raport CSV.")

col1, col2 = st.columns(2)
with col1:
    input_dir = st.text_input("Folder źródłowy:", value="input_photos")
with col2:
    output_dir = st.text_input("Folder docelowy:", value="sorted_photos")

with st.expander("Opis 7 kategorii (zgodnych ze skryptem)"):
    category_rules = st.text_area("Definicje kategorii:", value=DEFAULT_CATEGORY_DESCRIPTIONS, height=180)

st.divider()

col_btn1, col_btn2 = st.columns(2)
with col_btn1:
    preview_btn = st.button("👁️ Testuj na pierwszych 3 sesjach (Podgląd AI)")
with col_btn2:
    move_files = st.checkbox("Przenieś pliki zamiast kopiować", value=False)
    sort_btn = st.button("🚀 Sortuj wszystkie zdjęcia", type="primary")

# TRYB 1: PODGLĄD PIERWSZYCH 3 SESJI
if preview_btn:
    files = get_image_files(input_dir)
    if not files:
        st.error(f"Brak zdjęć w folderze `{input_dir}`.")
    else:
        with ThreadPoolExecutor(max_workers=CPU_THREADS) as pool:
            extracted = list(pool.map(extract_exif_info, files))
        photos = [x for x in extracted if not x["is_ss"]]
        sessions = build_sessions(photos, session_gap_hours)[:3]

        if not sessions:
            st.info("Brak sesji zdjęciowych (wykryto same zrzuty ekranu lub brak plików).")
        else:
            st.subheader(f"Podgląd {len(sessions)} pierwszych sesji ({model_name})")
            for s_idx, session in enumerate(sessions, start=1):
                session_dt = session[0]["dt"]
                try:
                    event_type, event_name, reason, loc_str, sample_paths = classify_session_with_vlm(
                        session, model_name, category_rules
                    )
                    dest_preview = resolve_target_dir(output_dir, event_type, event_name, session_dt)
                    st.markdown(f"### Sesja {s_idx} — `{session_dt.strftime('%Y-%m-%d %H:%M')}` ({len(session)} zdjęć | GPS: `{loc_str}`)")
                    st.markdown(f"**Kategoria:** `{event_type}` | **Folder:** `{dest_preview}`")
                    st.info(f"🤖 AI widzi: *{reason}*")

                    img_cols = st.columns(len(sample_paths))
                    for c_idx, sp in enumerate(sample_paths):
                        with img_cols[c_idx]:
                            st.image(sp, caption=os.path.basename(sp), use_container_width=True)
                except Exception as e:
                    st.error(f"Błąd analizy sesji {s_idx}: {e}")

# TRYB 2: PEŁNE SORTOWANIE Z RAPORTEM CSV
if sort_btn:
    files = get_image_files(input_dir)
    if not files:
        st.error(f"Brak zdjęć w folderze `{input_dir}`.")
    else:
        os.makedirs(output_dir, exist_ok=True)
        progress_bar = st.progress(0)
        status_text = st.empty()
        report_rows = []
        stats = {}

        status_text.text(f"Odczyt EXIF dla {len(files)} plików...")
        with ThreadPoolExecutor(max_workers=CPU_THREADS) as pool:
            extracted = list(pool.map(extract_exif_info, files))

        screenshots = [x["path"] for x in extracted if x["is_ss"]]
        photos = [x for x in extracted if not x["is_ss"]]

        if screenshots:
            ss_dir = os.path.join(output_dir, "_Zrzuty_ekranu")
            for sp in screenshots:
                orig_name, dest_path = transfer_file(sp, ss_dir, move_files)
                report_rows.append([orig_name, "", "", "_Zrzuty_ekranu", dest_path, "Wykryto zrzut ekranu"])
            stats["_Zrzuty_ekranu"] = len(screenshots)

        sessions = build_sessions(photos, session_gap_hours)
        total_steps = max(len(sessions), 1)
        completed_steps = 0

        def handle_session(sess):
            s_dt = sess[0]["dt"]
            try:
                ev_type, ev_name, reason, loc_str, _ = classify_session_with_vlm(
                    sess, model_name, category_rules
                )
            except Exception as err:
                ev_type = "Nieklasyfikowane"
                ev_name = f"Sesja_{s_dt.strftime('%Y%m%d_%H%M')}"
                reason = f"Błąd: {err}"
                loc_str = get_location_name([p["gps"] for p in sess])

            t_dir = resolve_target_dir(output_dir, ev_type, ev_name, s_dt)
            rows = []
            for p in sess:
                orig_name, dest_path = transfer_file(p["path"], t_dir, move_files)
                rows.append([
                    orig_name,
                    s_dt.strftime("%Y-%m-%d %H:%M"),
                    loc_str,
                    ev_type,
                    t_dir,
                    reason
                ])
            return t_dir, rows

        if sessions:
            with ThreadPoolExecutor(max_workers=gpu_workers) as gpu_pool:
                futures = [gpu_pool.submit(handle_session, s) for s in sessions]
                for fut in as_completed(futures):
                    t_dir, rows = fut.result()
                    report_rows.extend(rows)
                    rel_label = os.path.relpath(t_dir, output_dir)
                    stats[rel_label] = stats.get(rel_label, 0) + len(rows)
                    completed_steps += 1
                    status_text.text(f"Przetworzono sesji: {completed_steps}/{total_steps}")
                    progress_bar.progress(completed_steps / total_steps)
        else:
            progress_bar.progress(1.0)

        report_path = os.path.join(output_dir, "raport_sortowania.csv")
        with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(["Plik", "Data", "GPS", "Kategoria", "Folder_Docelowy", "Co_Widzialo_AI"])
            writer.writerows(report_rows)

        status_text.text("Zakończono!")
        st.success(f"Posortowano {len(report_rows)} plików. Raport zapisano w `{report_path}`.")
        if stats:
            st.bar_chart(stats)