"""Prompts for collecting handwritten Latin-script text (plan T1, docs/plan-text-recognition.md).

Per language: pangrams (cover every letter), words with every diacritic of the language,
short everyday sentences, and numbers/dates. All sentences are written for this project,
except a few well-known short pangrams (single sentences in common use).

Run from the repository root:  python -I analysis/text-prompts/make_latin_prompts.py
Writes analysis/text-prompts/latin_v1.jsonl (one {"id","text","lang","script","dir","category"}).
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

OUT = Path(__file__).resolve().parent / "latin_v1.jsonl"

PROMPTS: dict[str, dict[str, list[str]]] = {
    "nl": {
        "pangram": ["Pa's wijze lynx bezag vroom het fikse aquaduct.",
                    "Zwijg, quasi-gekke fotograaf! Dit belt vroom op een hemd."],
        "diacritics": ["één", "ideeën", "coördinatie", "reünie", "crème", "café", "naïef", "België",
                       "zeeën", "geïnteresseerd", "Eén keer", "egoïsme", "Ruïne"],
        "sentence": ["De trein naar Utrecht vertrekt om kwart over negen.",
                     "Mijn zus fietst elke ochtend naar school.",
                     "Wil je de ramen dichtdoen als het regent?",
                     "We hebben gisteren pannenkoeken gegeten.",
                     "Het huiswerk voor wiskunde is af.",
                     "Vergeet je jas niet, het waait hard!",
                     "De bibliotheek is op zaterdag tot vijf uur open.",
                     "IJsland ligt ver ten noorden van Schotland."],
        "number": ["12 maart 2026", "€ 4,95", "3,5 kg", "tel. 06-12345678", "1.250 mensen", "om 08:30 uur"],
    },
    "en": {
        "pangram": ["The quick brown fox jumps over the lazy dog.",
                    "Pack my box with five dozen liquor jugs."],
        "sentence": ["Please close the window when it starts to rain.",
                     "Our train leaves at a quarter past nine.",
                     "She walked her dog along the river this morning.",
                     "Did you remember to bring your homework?",
                     "The library is open until five on Saturdays.",
                     "We're going to visit my grandparents next week.",
                     "It's colder today than it was yesterday!",
                     "Write your answer in the box below."],
        "number": ["March 12, 2026", "$4.95", "3.5 kg", "1,250 people", "at 8:30 a.m.", "Room 204"],
    },
    "tr": {
        "pangram": ["Pijamalı hasta yağız şoföre çabucak güvendi.",
                    "Vize için gereken belgeleri Zehra ile Ferhat getirdi."],
        "diacritics": ["ığdır", "İstanbul", "çiçek", "şöyle", "ağaç", "güneş", "öğretmen", "kılıç",
                       "Işık", "Çarşamba", "Şubat", "Ölçü"],
        "sentence": ["Okula her sabah otobüsle gidiyorum.",
                     "Yarın hava güneşli olacak.",
                     "Kitabını masanın üstüne bıraktın mı?",
                     "Annem akşam yemeği için çorba yaptı.",
                     "Kütüphane cumartesi günü saat beşe kadar açık.",
                     "Ödevini bitirdikten sonra dışarı çıkabilirsin.",
                     "Bu soruyu birlikte çözelim.",
                     "Pencereyi kapatır mısın lütfen?"],
        "number": ["12 Mart 2026", "4,95 TL", "3,5 kg", "1.250 kişi", "saat 08.30", "5. sınıf"],
    },
    "es": {
        "pangram": ["El veloz murciélago hindú comía feliz cardillo y kiwi.",
                    "La cigüeña tocaba el saxofón detrás del palenque de paja."],
        "diacritics": ["año", "niño", "canción", "pingüino", "árbol", "están", "difícil", "último",
                       "¿Qué hora es?", "¡Qué bien!", "Ñandú", "Ángel"],
        "sentence": ["El tren sale a las nueve y cuarto.",
                     "Mi hermana va en bicicleta al colegio.",
                     "¿Puedes cerrar la ventana si llueve?",
                     "Ayer comimos tortilla con mis abuelos.",
                     "La biblioteca abre los sábados hasta las cinco.",
                     "No olvides tu chaqueta, hace mucho viento.",
                     "Escribe la respuesta debajo de la pregunta.",
                     "Mañana tenemos examen de matemáticas."],
        "number": ["12 de marzo de 2026", "4,95 €", "3,5 kg", "1.250 personas", "a las 8:30", "aula 204"],
    },
    "fr": {
        "pangram": ["Portez ce vieux whisky au juge blond qui fume.",
                    "Voix ambiguë d'un cœur qui au zéphyr préfère les jattes de kiwis."],
        "diacritics": ["élève", "à", "où", "forêt", "garçon", "Noël", "maïs", "cœur", "sœur", "Ève",
                       "déjà", "naïve", "aiguë", "ça", "là-bas", "Ça va ?", "« Bonjour »", "œuvre", "Lætitia"],
        "sentence": ["Le train part à neuf heures et quart.",
                     "Ma sœur va à l'école à vélo.",
                     "Peux-tu fermer la fenêtre s'il pleut ?",
                     "Hier, nous avons mangé des crêpes chez nos grands-parents.",
                     "La bibliothèque est ouverte le samedi jusqu'à dix-sept heures.",
                     "N'oublie pas ta veste, il y a beaucoup de vent !",
                     "Écris ta réponse sous la question.",
                     "Demain, nous avons un contrôle de mathématiques."],
        "number": ["12 mars 2026", "4,95 €", "3,5 kg", "1 250 personnes", "à 8 h 30", "salle 204"],
    },
    "ms": {
        "letters": ["Kucing hitam yang gemuk itu melompat ke atas pagar zink, lalu mengejar seekor burung qari.",
                    "Fikri dan Wawa membeli vitamin, jem, dan ubi keledek di pasar.",
                    "Encik Xavier menaiki teksi ke stesen bas."],
        "sentence": ["Kereta api bertolak pada pukul sembilan suku.",
                     "Adik saya berbasikal ke sekolah setiap pagi.",
                     "Tolong tutup tingkap jika hujan turun.",
                     "Semalam kami makan nasi lemak bersama datuk dan nenek.",
                     "Perpustakaan dibuka hingga pukul lima pada hari Sabtu.",
                     "Jangan lupa bawa payung, langit sudah gelap.",
                     "Tulis jawapan anda di bawah soalan.",
                     "Esok kami ada ujian matematik."],
        "number": ["12 Mac 2026", "RM 4.95", "3.5 kg", "1,250 orang", "pukul 8.30 pagi", "bilik 204"],
    },
    "id": {
        "letters": ["Zaki dan Fikri membawa vas, kue, dan jahe ke rumah Wulan di Quezon.",
                    "Hujan gerimis membasahi jalan, tapi Yoga tetap bersepeda ke pasar.",
                    "Cici dan Xena menonton film di bioskop."],
        "sentence": ["Kereta berangkat pukul sembilan lewat seperempat.",
                     "Adik saya naik sepeda ke sekolah setiap pagi.",
                     "Tolong tutup jendela kalau hujan turun.",
                     "Kemarin kami makan nasi goreng bersama kakek dan nenek.",
                     "Perpustakaan buka sampai pukul lima pada hari Sabtu.",
                     "Jangan lupa bawa payung, langit sudah mendung.",
                     "Tuliskan jawabanmu di bawah pertanyaan.",
                     "Besok kami ada ulangan matematika."],
        "number": ["12 Maret 2026", "Rp 4.950", "3,5 kg", "1.250 orang", "pukul 08.30", "ruang 204"],
    },
}


def main() -> None:
    rows = []
    for lang, cats in PROMPTS.items():
        k = 0
        for cat, texts in cats.items():
            for text in texts:
                k += 1
                rows.append({"id": f"lat1-{lang}-{k:03d}", "text": unicodedata.normalize("NFC", text),
                             "lang": lang, "script": "Latn", "dir": "ltr", "category": cat})
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "prompts ->", OUT.name)


if __name__ == "__main__":
    main()
