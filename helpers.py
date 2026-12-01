import os
import re
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, 'images')
IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.webp')

# Historical team name (in the data) -> current 2026 team identity
TEAM_MAP = {
    "McLaren": "McLaren", "Williams": "Williams", "Haas F1 Team": "Haas F1 Team",
    "Red Bull Racing": "Red Bull Racing", "Mercedes": "Mercedes", "Ferrari": "Ferrari",
    "Toro Rosso": "Racing Bulls", "AlphaTauri": "Racing Bulls", "RB": "Racing Bulls", "Racing Bulls": "Racing Bulls",
    "Sauber": "Audi", "Alfa Romeo Racing": "Audi", "Alfa Romeo": "Audi", "Kick Sauber": "Audi", "Audi": "Audi",
    "Force India": "Aston Martin", "Racing Point": "Aston Martin", "Aston Martin": "Aston Martin",
    "Renault": "Alpine", "Alpine": "Alpine",
    "Cadillac": "Cadillac",
}

# Kept for reference; image lookup below no longer needs exact filenames
TEAM_IMAGE = {
    "McLaren": "McLaren.png", "Williams": "Williams.png", "Haas F1 Team": "Haas_F1_Team.png",
    "Red Bull Racing": "Red_Bull_Racing.png", "Mercedes": "Mercedes.png", "Ferrari": "Ferrari.png",
    "Racing Bulls": "Racing_Bulls.png", "Audi": "Audi.png", "Aston Martin": "Aston_Martin.png",
    "Alpine": "Alpine.png", "Cadillac": "Cadillac.png",
}

DRIVER_NAMES = {
    "VER": "Max Verstappen", "HAM": "Lewis Hamilton", "LEC": "Charles Leclerc", "NOR": "Lando Norris",
    "RUS": "George Russell", "PIA": "Oscar Piastri", "ALO": "Fernando Alonso", "SAI": "Carlos Sainz",
    "PER": "Sergio Perez", "STR": "Lance Stroll", "GAS": "Pierre Gasly", "OCO": "Esteban Ocon",
    "ALB": "Alexander Albon", "TSU": "Yuki Tsunoda", "HUL": "Nico Hulkenberg", "BOT": "Valtteri Bottas",
    "RIC": "Daniel Ricciardo", "VET": "Sebastian Vettel", "RAI": "Kimi Raikkonen", "MAG": "Kevin Magnussen",
    "ZHO": "Guanyu Zhou", "SAR": "Logan Sargeant", "DEV": "Nyck de Vries", "LAW": "Liam Lawson",
    "COL": "Franco Colapinto", "BEA": "Oliver Bearman", "ANT": "Kimi Antonelli", "HAD": "Isack Hadjar",
    "BOR": "Gabriel Bortoleto", "LAT": "Nicholas Latifi", "MSC": "Mick Schumacher", "GIO": "Antonio Giovinazzi",
    "KVY": "Daniil Kvyat", "GRO": "Romain Grosjean", "MAZ": "Nikita Mazepin", "AIT": "Jack Aitken",
    "FIT": "Pietro Fittipaldi", "KUB": "Robert Kubica", "HAR": "Brendon Hartley", "SIR": "Sergey Sirotkin",
    "ERI": "Marcus Ericsson", "VAN": "Stoffel Vandoorne", "LIN": "Arvid Lindblad",
}


def full_name(code):
    return DRIVER_NAMES.get(code, code)


def current_team(team):
    return TEAM_MAP.get(team, team)


def _normalize(text):
    """'Red Bull Racing', 'red_bull_racing.png', 'Red-Bull-Racing.PNG.png' -> 'redbullracing'"""
    stem = text.lower()
    while os.path.splitext(stem)[1] in IMAGE_EXTS:      # strip one or more image extensions
        stem = os.path.splitext(stem)[0]
    return re.sub(r'[^a-z0-9]', '', stem)


@st.cache_data
def _image_index(folder):
    """Map normalized filename -> full path for every image in a folder."""
    index = {}
    if os.path.isdir(folder):
        for f in os.listdir(folder):
            full = os.path.join(folder, f)
            if os.path.isfile(full) and f.lower().endswith(IMAGE_EXTS):
                index[_normalize(f)] = full
    return index


def find_team_image(team):
    """Find a team's car image regardless of spaces/underscores/capitals/extension."""
    return _image_index(IMAGES_DIR).get(_normalize(team))


def find_driver_photo(code):
    """Find a driver photo in images/drivers named by code (HAM.png, ham.jpg, ...)."""
    return _image_index(os.path.join(IMAGES_DIR, 'drivers')).get(_normalize(code))


def list_images():
    """Diagnostic: the filenames the app can see in the images folder."""
    return sorted(os.listdir(IMAGES_DIR)) if os.path.isdir(IMAGES_DIR) else []


@st.cache_data
def load_laps():
    return pd.read_csv(os.path.join(BASE_DIR, 'f1_laps.csv'))


@st.cache_data
def load_results():
    return pd.read_csv(os.path.join(BASE_DIR, 'f1_results.csv'))
