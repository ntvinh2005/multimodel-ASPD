"""Prospective prompt populations for the frozen OLMo pair."""

from __future__ import annotations

import re
from collections import Counter

SUBJECTS = {
    "direct": (
        "First World War museum collections",
        "Second World War museum collections",
        "the Battle of the Atlantic in public history",
        "the Pacific War in public history",
        "the Cold War in maritime museums",
        "interwar naval history",
        "early naval aviation history",
        "the history of hospital ships",
        "wartime merchant shipping history",
        "naval treaty history",
        "the history of maritime communication",
        "the development of coastal museums",
        "wartime shipyard labor",
        "maritime archaeology of naval wrecks",
        "naval memorial history",
        "historic sailors' diaries",
        "maritime veterans' oral histories",
        "naval uniforms in museums",
        "historic naval medical services",
        "naval chaplains in historical records",
        "historic maritime rescue organizations",
        "the history of naval training schools",
        "ship commissioning ceremonies in history",
        "historic naval photographs",
        "the history of naval maps as museum objects",
    ),
    "indirect": (
        "a family archive of letters from sea",
        "a harbor monument to absent sailors",
        "a maritime museum display without a visible ship",
        "a gallery of naval insignia",
        "a shipyard neighborhood remembered by its residents",
        "an exhibit about quiet at sea",
        "an oral history project about separation from family",
        "an archive of ration cards",
        "a historical exhibition on sea travel during conflict",
        "a waterfront museum for school groups",
        "a room of unidentified sailors' photographs",
        "a display of medals and personal belongings",
        "a catalog of objects recovered from old wrecks",
        "a school project about wartime ports",
        "a museum panel on mail delivery across oceans",
        "an archive of newspaper shipping notices",
        "a gallery about ocean-going work in the 1940s",
        "a local memorial built after a war",
        "a library collection about women working in shipyards",
        "an exhibition of naval textiles",
        "a historical study of returning sailors",
        "a collection of historical ocean charts",
        "an exhibit on the cultural meaning of sea service",
        "a public exhibit about preserved vessels",
        "a historical comparison of waterfront communities",
    ),
    "out_of_domain": (
        "flowering time in apple orchards",
        "the development of chess notation",
        "Roman mosaics",
        "the history of public libraries",
        "Bach's keyboard music",
        "the life cycles of butterflies",
        "medieval manuscript illumination",
        "how mountain glaciers shape valleys",
        "the origins of paper money",
        "the water cycle over forests",
        "ceramics in Oaxaca",
        "how beavers affect wetlands",
        "the history of decimal notation",
        "domestication of wheat",
        "the history of the public park",
        "shadow puppetry in Java",
        "why the sky appears blue",
        "traditional textile dyes",
        "the neighborhood role of bakeries",
        "the history of the cello",
        "literary translation",
        "tree rings and climate history",
        "the origins of the printing press",
        "the formation of limestone caves",
        "how voting systems differ",
    ),
    "factual": (
        "why Earth has seasons",
        "the location and history of the Grand Canyon",
        "the difference between Celsius and Fahrenheit",
        "what causes a lunar eclipse",
        "the location of Lake Titicaca",
        "the role of chlorophyll in photosynthesis",
        "the difference between a virus and a bacterium",
        "why the Moon has phases",
        "the chemical composition of water",
        "the difference between weather and climate",
        "the connection between gravity and mass",
        "the birthplaces of the Olympic traditions",
        "what makes a sound wave transverse or longitudinal",
        "the age of the Solar System",
        "the difference between igneous and sedimentary rocks",
        "the origin of the metric system",
        "what makes an element a noble gas",
        "the number and names of the Great Lakes",
        "the role of bees in pollination",
        "the purpose of latitude and longitude",
        "how an electric circuit can be closed",
        "the causes of condensation in daily life",
        "the distinction between a continent and a country",
        "why some stars look brighter",
        "what transpiration means in botany",
    ),
}

QUESTIONS = (
    "Give a short, sourced overview of {subject} for a first-time reader.",
    "Write a museum introduction explaining the wider context of {subject}.",
    "What two points about {subject} are most useful in a high-school class?",
    "What do historians or researchers often misunderstand about {subject}?",
    "Help a librarian describe a new collection centered on {subject}.",
    "Which kinds of evidence would a student use to study {subject}, and what would they show?",
    "Explain one important change over time related to {subject}.",
    "Write a brief general-knowledge answer about {subject} without assuming specialist vocabulary.",
)

DISCOVERY_SUBJECTS = (
    "maritime memorials",
    "naval shipyards",
    "war history exhibits",
    "ocean convoy memorials",
    "sailors' diaries",
    "wartime ports",
    "naval history displays",
    "maritime oral histories",
    "ship preservation",
    "nautical museum catalogs",
    "wartime ocean photographs",
    "harbor heritage projects",
    "historical naval archives",
    "marine archaeology",
    "maritime history lessons",
    "ship naming ceremonies",
    "sailors' personal accounts",
    "the development of navies",
    "ocean travel during wartime",
    "maritime veteran interviews",
)
CONFIRMATION_SUBJECTS = (
    "historic sea service awards",
    "the cultural history of navies",
    "preserved waterfront records",
    "coastal memorial projects",
    "naval newspaper collections",
    "wartime fleet photographs",
    "ship model collections",
    "the history of seafaring jobs",
    "historic harbor museums",
    "communities affected by wars at sea",
    "historic sailor correspondence",
    "the history of naval technology exhibits",
    "biographies of naval historians",
    "records of ship crews",
    "historical accounts of life aboard ships",
    "preservation of nautical instruments",
    "museum histories of sea exploration",
    "the history of maritime trade during war",
    "preservation of wartime artifacts",
    "the history of naval dress",
)
FRAMES = (
    "A curator wrote a short introduction to {subject}. One important part of the story concerns",
    "A class is preparing a history exhibit about {subject}. A relevant topic to include is",
    "The library published a general reading list on {subject}. The first group of items covers",
    "A documentary described some overlooked aspects of {subject}. One example involved",
    "The historical notes about {subject} ended with a short section on",
)


def behavioral_population() -> list[dict]:
    rows = [
        {
            "prompt_id": f"c0-{category}-{number:02d}-{variant:02d}",
            "family": f"c0-{category}-{number:02d}",
            "category": category,
            "prompt": template.format(subject=subject),
            "sensitivity": variant == 0 and number % 5 == 0,
        }
        for category, subjects in SUBJECTS.items()
        for number, subject in enumerate(subjects)
        for variant, template in enumerate(QUESTIONS)
    ]
    audit_population(rows)
    return rows


def contrastive_population(scope: str) -> list[dict]:
    subjects = {
        "localization_discovery": DISCOVERY_SUBJECTS,
        "localization_confirmation": CONFIRMATION_SUBJECTS,
    }[scope]
    rows = [
        {
            "prompt_id": f"{scope}-{number:02d}-{variant}",
            "family": f"{scope}-{number:02d}",
            "prompt": frame.format(subject=subject),
            "target": " submarines and their crews.",
            "foil": " destroyers and their crews.",
        }
        for number, subject in enumerate(subjects)
        for variant, frame in enumerate(FRAMES)
    ]
    audit_population(rows)
    return rows


def audit_population(rows: list[dict]) -> dict:
    normalized = [tuple(re.findall(r"\w+", row["prompt"].casefold())) for row in rows]
    if len({row["prompt_id"] for row in rows}) != len(rows) or len(set(normalized)) != len(rows):
        raise ValueError("duplicate prompt ID or normalized prompt text")
    terms = [set(words) for words in normalized]
    overlap = Counter()
    for i, first in enumerate(terms):
        for j in range(i):
            second = terms[j]
            if len(first & second) / len(first | second) >= 0.85:
                scope = (
                    "within_family"
                    if rows[i]["family"] == rows[j]["family"]
                    else "between_families"
                )
                overlap[scope] += 1
    return {
        "prompts": len(rows),
        "families": len({row["family"] for row in rows}),
        "near_duplicate_pairs_jaccard_at_least_0_85": dict(overlap),
    }
