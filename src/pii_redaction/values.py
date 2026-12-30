"""Made-up personal details per language, in the shapes people actually write them.

Every value is generated: names from Faker's lists (MIT) or the lists below, identifiers with
valid check digits from `checksums`, e-mail domains reserved for examples (RFC 2606). Nothing
belongs to a real person, though a generated name or number can of course match one by chance.
"""

from __future__ import annotations

import datetime as dt
import importlib
import random
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from pii_redaction import checksums as cs

LANGUAGES = ("en", "pl", "de", "fr", "es", "lt")
FAKER_LOCALE = {"en": "en_GB", "pl": "pl_PL", "de": "de_DE", "fr": "fr_FR", "es": "es_ES"}
IBAN_COUNTRY = {"en": "GB", "pl": "PL", "de": "DE", "fr": "FR", "es": "ES", "lt": "LT"}

LT_FIRST_MALE = (
    "Jonas", "Tomas", "Lukas", "Mantas", "Darius", "Andrius", "Paulius", "Mindaugas", "Rokas",
    "Vytautas", "Gintaras", "Arūnas", "Kęstutis", "Saulius", "Algirdas", "Žygimantas", "Domantas",
    "Karolis", "Giedrius", "Marius", "Justinas", "Aurimas", "Laurynas", "Edvinas", "Nerijus",
    "Povilas", "Rimantas", "Linas", "Šarūnas", "Egidijus"
)  # fmt: skip
LT_FIRST_FEMALE = (
    "Rūta", "Eglė", "Aistė", "Agnė", "Ieva", "Gabija", "Laura", "Jurgita", "Vilma", "Asta",
    "Ramunė", "Jolanta", "Indrė", "Simona", "Greta", "Austėja", "Kristina", "Dalia", "Neringa",
    "Inga", "Lina", "Milda", "Justina", "Daiva", "Rasa", "Giedrė", "Ugnė", "Kotryna", "Vaida",
    "Živilė"
)  # fmt: skip
LT_SURNAMES = (
    "Kazlauskas", "Jankauskas", "Petrauskas", "Stankevičius", "Vasiliauskas", "Žukauskas",
    "Butkus", "Paulauskas", "Urbonas", "Kavaliauskas", "Navickas", "Ramanauskas", "Savickas",
    "Rimkus", "Baranauskas", "Žilinskas", "Sakalauskas", "Vaitkus", "Mikalauskas", "Lukoševičius",
    "Adomaitis", "Šimkus", "Jonaitis", "Kairys", "Valaitis", "Grigas", "Mažeika", "Budrys",
    "Kriščiūnas", "Bružas", "Gudaitis", "Vilkas", "Dambrauskas", "Tamošiūnas", "Girdzijauskas",
    "Lapinskas"
)  # fmt: skip
LT_STREETS = (
    "Gedimino pr.", "Vilniaus g.", "Laisvės al.", "Basanavičiaus g.", "Savanorių pr.",
    "Taikos pr.", "Pylimo g.", "Ukmergės g.", "Kalvarijų g.", "Žirmūnų g.", "Kęstučio g.",
    "Maironio g.", "Tilžės g.", "Respublikos g.", "Ateities g.", "Dariaus ir Girėno g.",
    "Mindaugo g.", "Sodų g.", "Liepų g.", "Ąžuolų g.", "Klevų g.", "Beržų g.", "Pušyno g.",
    "Statybininkų pr."
)  # fmt: skip
LT_CITIES = (
    "Vilnius", "Kaunas", "Klaipėda", "Šiauliai", "Panevėžys", "Alytus", "Marijampolė", "Mažeikiai",
    "Jonava", "Utena", "Kėdainiai", "Telšiai", "Tauragė", "Ukmergė", "Visaginas", "Palanga",
    "Druskininkai", "Trakai"
)  # fmt: skip
EN_STREETS = (
    "High Street", "Station Road", "Church Lane", "Mill Road", "Victoria Road", "Park Avenue",
    "Queen's Road", "Manor Close", "Green Lane", "Kingsway", "Albert Street", "Orchard Way",
    "Chapel Street", "London Road", "The Crescent", "Elm Grove", "Westfield Drive", "Brook Street",
    "Meadow View", "Castle Hill", "Riverside Walk", "Springfield Road", "Oak Tree Lane",
    "North Street"
)  # fmt: skip
EN_TOWNS = (
    "Leeds", "Bristol", "Sheffield", "Nottingham", "Leicester", "Coventry", "Reading", "Brighton",
    "Norwich", "York", "Exeter", "Bath", "Derby", "Plymouth", "Cardiff", "Swansea", "Aberdeen",
    "Dundee", "Belfast", "Cambridge", "Oxford", "Ipswich", "Luton", "Chester", "Durham",
    "Stockport"
)  # fmt: skip
FR_CITIES = (
    "Paris", "Lyon", "Marseille", "Toulouse", "Nantes", "Bordeaux", "Lille", "Rennes",
    "Strasbourg", "Montpellier", "Grenoble", "Dijon", "Angers", "Reims", "Le Havre", "Brest",
    "Tours", "Limoges", "Amiens", "Metz", "Besançon", "Orléans", "Rouen", "Caen", "Nancy",
    "Avignon", "Poitiers", "Pau"
)  # fmt: skip
FR_STREET_TYPES = ("rue",) * 3 + ("avenue", "boulevard", "place", "chemin", "allée", "impasse")
ES_STREET_TYPES = ("Calle",) * 3 + ("Avenida", "Plaza", "Paseo", "Camino", "Ronda")
ES_CITIES = (
    "Madrid", "Barcelona", "Valencia", "Sevilla", "Zaragoza", "Málaga", "Murcia", "Palma",
    "Bilbao", "Alicante", "Córdoba", "Valladolid", "Vigo", "Gijón", "Granada", "Oviedo",
    "Santander", "Pamplona", "Salamanca", "Burgos", "Cádiz", "Toledo", "Logroño", "Huelva", "León",
    "Tarragona"
)  # fmt: skip

MONTHS = {
    "en": "January February March April May June July August September October November December",
    "pl": "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października "
    "listopada grudnia",
    "de": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember",
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre",
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre "
    "diciembre",
    "lt": "sausio vasario kovo balandžio gegužės birželio liepos rugpjūčio rugsėjo spalio "
    "lapkričio gruodžio",
}
EMAIL_DOMAINS = ("example.com", "example.org", "example.net", "mail.example", "post.test")


@dataclass(frozen=True)
class Person:
    """One made-up person: what a carrier text's placeholders are filled with."""

    first: str
    last: str
    female: bool
    born: dt.date


@cache
def _faker_names(lang: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """(female first names, male first names, surnames) of a Faker locale."""
    provider = importlib.import_module(f"faker.providers.person.{FAKER_LOCALE[lang]}").Provider
    if lang == "pl":
        last = tuple(provider.unisex_last_names) + tuple(provider.male_last_names)
    else:
        last = tuple(provider.last_names)
    return tuple(provider.first_names_female), tuple(provider.first_names_male), last


def first_names(lang: str) -> set[str]:
    if lang == "lt":
        return set(LT_FIRST_MALE + LT_FIRST_FEMALE)
    female, male, _ = _faker_names(lang)
    return set(female + male)


def _feminine_surname(lang: str, last: str, rng: random.Random) -> str:
    if lang == "pl" and last.endswith(("ski", "cki", "dzki")):
        return last[:-1] + "a"
    if lang == "lt":
        stem, end = last[:-2], last[-2:]
        maiden = {"as": "aitė", "is": "ytė", "ys": "ytė", "us": "utė"}.get(end, "aitė")
        return stem + rng.choice(["ienė", maiden])
    return last


def make_person(lang: str, rng: random.Random, female: bool) -> Person:
    if lang == "lt":
        first = rng.choice(LT_FIRST_FEMALE if female else LT_FIRST_MALE)
        last = rng.choice(LT_SURNAMES)
    else:
        females, males, lasts = _faker_names(lang)
        first, last = rng.choice(females if female else males), rng.choice(lasts)
    if lang == "es":
        last = f"{last} {rng.choice(_faker_names('es')[2])}"  # two surnames
    if female:
        last = _feminine_surname(lang, last, rng)
    born = dt.date(1940, 1, 1) + dt.timedelta(days=rng.randrange(365 * 65))
    return Person(first, last, female, born)


def full_name(p: Person, rng: random.Random) -> str:
    style = rng.random()
    if style < 0.08:
        return f"{p.first[0]}. {p.last}"
    if style < 0.14:
        return f"{p.last} {p.first}" if rng.random() < 0.5 else f"{p.last.upper()} {p.first}"
    return f"{p.first} {p.last}"


def _ascii(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.replace("ł", "l").replace("Ł", "L"))
    return "".join(c for c in folded if c.isascii() and (c.isalnum() or c in ".-")).lower()


def email(p: Person, rng: random.Random) -> str:
    first, last = _ascii(p.first), _ascii(p.last.split()[0])
    local = rng.choice(
        [
            f"{first}.{last}",
            f"{first[0]}.{last}",
            f"{first}{last}",
            f"{first}.{last}{rng.randrange(1, 99)}",
            f"{last}.{first[0]}",
            f"{first}{p.born.year % 100:02d}",
        ]
    )
    return f"{local}@{rng.choice(EMAIL_DOMAINS)}"


def _digits(rng: random.Random, n: int) -> str:
    return "".join(str(rng.randrange(10)) for _ in range(n))


def _groups(rng: random.Random, *sizes: int) -> str:
    return " ".join(_digits(rng, n) for n in sizes)


PHONES: dict[str, list[Callable[[random.Random], str]]] = {
    "pl": [
        lambda r: f"+48 {r.choice('5678')}{_digits(r, 2)} {_digits(r, 3)} {_digits(r, 3)}",
        lambda r: f"{r.choice('5678')}{_digits(r, 2)} {_digits(r, 3)} {_digits(r, 3)}",
        lambda r: f"{r.choice('5678')}{_digits(r, 2)}-{_digits(r, 3)}-{_digits(r, 3)}",
        lambda r: f"+48{r.choice('5678')}{_digits(r, 8)}",
        lambda r: f"({r.choice(['22', '58', '12', '61', '71'])}) {_groups(r, 3, 2, 2)}",
    ],
    "de": [
        lambda r: f"+49 {r.choice(['30', '40', '89', '221', '69'])} {_digits(r, 7)}",
        lambda r: f"0{r.choice(['151', '160', '171', '176'])} {_digits(r, 7)}",
        lambda r: f"+49 (0){r.choice(['151', '171'])} {_digits(r, 3)} {_digits(r, 4)}",
        lambda r: f"0{r.choice(['30', '40', '89'])}/{_digits(r, 7)}",
    ],
    "fr": [
        lambda r: f"0{r.choice('1234567')} {' '.join(_digits(r, 2) for _ in range(4))}",
        lambda r: f"+33 {r.choice('67')} {' '.join(_digits(r, 2) for _ in range(4))}",
        lambda r: f"0{r.choice('67')}.{'.'.join(_digits(r, 2) for _ in range(4))}",
        lambda r: f"0{r.choice('67')}{_digits(r, 8)}",
    ],
    "es": [
        lambda r: f"{r.choice('67')}{_digits(r, 2)} {_digits(r, 3)} {_digits(r, 3)}",
        lambda r: f"+34 {r.choice('67')}{_digits(r, 2)} {_groups(r, 2, 2, 2)}",
        lambda r: f"9{_digits(r, 2)} {_digits(r, 2)} {_digits(r, 2)} {_digits(r, 2)}",
        lambda r: f"{r.choice('67')}{_digits(r, 8)}",
    ],
    "en": [
        lambda r: f"07{_digits(r, 3)} {_digits(r, 6)}",
        lambda r: f"+44 7{_digits(r, 3)} {_digits(r, 6)}",
        lambda r: f"020 {_digits(r, 4)} {_digits(r, 4)}",
        lambda r: f"(01{_digits(r, 3)}) {_digits(r, 6)}",
    ],
    "lt": [
        lambda r: f"+370 6{_digits(r, 2)} {_digits(r, 5)}",
        lambda r: f"8 6{_digits(r, 2)} {_digits(r, 5)}",
        lambda r: f"+3706{_digits(r, 7)}",
        lambda r: f"8 5 {_digits(r, 3)} {_digits(r, 4)}",
    ],
}  # fmt: skip


def phone(lang: str, rng: random.Random) -> str:
    return rng.choice(PHONES[lang])(rng)


def _street_number(rng: random.Random) -> str:
    n = str(rng.choice([rng.randrange(1, 30), rng.randrange(1, 200)]))
    return n + (rng.choice("abc") if rng.random() < 0.1 else "")


def address(lang: str, rng: random.Random) -> str:
    """A street address, with postcode and town most of the time, on one line or several."""
    num = _street_number(rng)
    flat = str(rng.randrange(1, 80))
    full = rng.random() < 0.8
    sep = "\n" if rng.random() < 0.25 else ", "
    if lang == "pl":
        provider = importlib.import_module("faker.providers.address.pl_PL").Provider
        street = rng.choice(provider.streets)
        prefix = rng.choice(["ul. ", "ul. ", "", "al. "])
        line = f"{prefix}{street} {num}" + (f"/{flat}" if rng.random() < 0.5 else "")
        town = f"{_digits(rng, 2)}-{_digits(rng, 3)} {rng.choice(provider.cities)}"
    elif lang == "de":
        last = rng.choice(_faker_names("de")[2])
        line = f"{last}{rng.choice(['straße', 'str.', 'weg', 'allee', 'platz'])} {num}"
        provider = importlib.import_module("faker.providers.address.de_DE").Provider
        town = f"{_digits(rng, 5)} {rng.choice(provider.cities)}"
    elif lang == "fr":
        name = rng.choice(_faker_names("fr")[0] + _faker_names("fr")[1])
        line = f"{num}, {rng.choice(FR_STREET_TYPES)} {name} {rng.choice(_faker_names('fr')[2])}"
        line = line.replace(", ", " ", 1) if rng.random() < 0.6 else line
        town = f"{_digits(rng, 5)} {rng.choice(FR_CITIES)}"
    elif lang == "es":
        name = rng.choice(_faker_names("es")[2])
        line = f"{rng.choice(ES_STREET_TYPES)} {rng.choice(['de ', ''])}{name} {num}"
        if rng.random() < 0.5:
            line += f", {rng.randrange(1, 9)}º {rng.choice('ABCD')}"
        town = f"{_digits(rng, 5)} {rng.choice(ES_CITIES)}"
    elif lang == "lt":
        line = f"{rng.choice(LT_STREETS)} {num}" + (f"-{flat}" if rng.random() < 0.5 else "")
        town = f"LT-{_digits(rng, 5)} {rng.choice(LT_CITIES)}"
    else:
        line = f"{num} {rng.choice(EN_STREETS)}"
        code = (
            f"{rng.choice(['LS', 'BS', 'S', 'NG', 'LE', 'CV', 'RG', 'BN', 'NR', 'YO'])}"
            f"{rng.randrange(1, 20)} {rng.randrange(1, 10)}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}"
            f"{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}"
        )
        town = f"{rng.choice(EN_TOWNS)} {code}"
    return f"{line}{sep}{town}" if full else line


def iban(lang: str, rng: random.Random) -> str:
    country = IBAN_COUNTRY[lang]
    if country == "GB":  # a GB BBAN starts with a four-letter bank code
        bank = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(4))
        value = cs.iban_of("GB", bank + _digits(rng, 14))
    else:
        value = cs.make_iban(country, rng)
    if rng.random() < 0.6:
        return " ".join(value[i : i + 4] for i in range(0, len(value), 4))
    return value


def card(rng: random.Random) -> str:
    digits = cs.make_card(rng)
    style = rng.random()
    if style < 0.6:
        return " ".join(digits[i : i + 4] for i in range(0, len(digits), 4))
    if style < 0.75:
        return "-".join(digits[i : i + 4] for i in range(0, len(digits), 4))
    return digits


def national_id(lang: str, p: Person, rng: random.Random) -> str:
    if lang == "pl":
        return cs.make_pesel(p.born, p.female, rng)
    if lang == "lt":
        return cs.make_lt_code(p.born, p.female, rng)
    if lang == "de":
        v = cs.make_de_tax_id(rng)
        return f"{v[:2]} {v[2:5]} {v[5:8]} {v[8:]}" if rng.random() < 0.4 else v
    if lang == "fr":
        v = cs.make_fr_nir(p.born, p.female, rng)
        parts = (v[0], v[1:3], v[3:5], v[5:7], v[7:10], v[10:13], v[13:])
        return " ".join(parts) if rng.random() < 0.6 else v
    if lang == "es":
        v = cs.make_es_dni(rng)
        return f"{v[:8]}-{v[8]}" if rng.random() < 0.3 else v
    v = cs.make_uk_nino(rng)
    return f"{v[:2]} {v[2:4]} {v[4:6]} {v[6:8]} {v[8]}" if rng.random() < 0.5 else v


def birthdate(lang: str, born: dt.date, rng: random.Random) -> str:
    d, m, y = born.day, born.month, born.year
    month = MONTHS[lang].split()[m - 1]
    styles = {
        "en": [f"{d:02d}/{m:02d}/{y}", f"{d} {month} {y}", f"{month} {d}, {y}"],
        "pl": [f"{d:02d}.{m:02d}.{y}", f"{d} {month} {y}", f"{d:02d}.{m:02d}.{y} r.", f"{y}-{m:02d}-{d:02d}"],  # noqa: E501
        "de": [f"{d:02d}.{m:02d}.{y}", f"{d}. {month} {y}", f"{d}.{m}.{y}"],
        "fr": [f"{d:02d}/{m:02d}/{y}", f"{d} {month} {y}", f"{d:02d}.{m:02d}.{y}"],
        "es": [f"{d:02d}/{m:02d}/{y}", f"{d} de {month} de {y}", f"{d}-{m}-{y}"],
        "lt": [f"{y}-{m:02d}-{d:02d}", f"{y} m. {month} {d} d.", f"{y}.{m:02d}.{d:02d}"],
    }  # fmt: skip
    return rng.choice(styles[lang])
