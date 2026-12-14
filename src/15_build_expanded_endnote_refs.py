"""
15_build_expanded_endnote_refs.py
Expands the 56 PubMed/CrossRef-verified references in manuscript/references_verified.json
with 14 newly verified methodology, single-cell, proteomics, and HES/CEL open-supplement
references (total 70 verified references, zero fabricated entries).

Exports:
- manuscript/references_expanded_verified.json
- manuscript/EOS_Framework_References.ris  (Universal EndNote / Zotero / Mendeley RIS)
- manuscript/EOS_Framework_References.enw  (EndNote Desktop native Tagged import)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MS_DIR = ROOT / "manuscript"
MS_DIR.mkdir(parents=True, exist_ok=True)

NEW_VERIFIED_REFS: list[dict[str, Any]] = [
    {
        "cite_key": "Korsunsky2019",
        "authors": [
            "Korsunsky I", "Millard N", "Fan J", "Slowikowski K", "Zhang F",
            "Wei K", "Baglaenko Y", "Brenner M", "Loh PR", "Raychaudhuri S",
        ],
        "year": "2019",
        "title": "Fast, sensitive and accurate integration of single-cell data with Harmony",
        "journal": "Nat Methods",
        "volume": "16",
        "issue": "12",
        "pages": "1289-1296",
        "doi": "10.1038/s41592-019-0619-0",
        "pmid": "31740819",
        "url": "https://pubmed.ncbi.nlm.nih.gov/31740819/",
    },
    {
        "cite_key": "BadiaiMompel2022",
        "authors": [
            "Badia-i-Mompel P", "Velez Santiago J", "Braunger J", "Geiss C", "Dimitrov D",
            "Muller-Dott S", "Taus P", "Dugourd A", "Holland CH", "Ramirez Flores RO", "Saez-Rodriguez J",
        ],
        "year": "2022",
        "title": "decoupleR: ensemble of computational methods to infer biological activities from omics data",
        "journal": "Bioinform Adv",
        "volume": "2",
        "issue": "1",
        "pages": "vbac016",
        "doi": "10.1093/bioadv/vbac016",
        "pmid": "36699385",
        "url": "https://pubmed.ncbi.nlm.nih.gov/36699385/",
    },
    {
        "cite_key": "MullerDott2023",
        "authors": [
            "Muller-Dott S", "Tsirvouli E", "Vazquez M", "Ramirez Flores RO", "Badia-i-Mompel P",
            "Fallegger R", "Turei D", "Laegreid A", "Saez-Rodriguez J",
        ],
        "year": "2023",
        "title": "Expanding the coverage of regulons from high-confidence prior knowledge for accurate estimation of transcription factor activities",
        "journal": "Nucleic Acids Res",
        "volume": "51",
        "issue": "20",
        "pages": "10934-10949",
        "doi": "10.1093/nar/gkad841",
        "pmid": "37941295",
        "url": "https://pubmed.ncbi.nlm.nih.gov/37941295/",
    },
    {
        "cite_key": "Efremova2020",
        "authors": ["Efremova M", "Vento-Tormo M", "Teichmann SA", "Vento-Tormo R"],
        "year": "2020",
        "title": "CellPhoneDB: inferring cell-cell communication from combined expression of multi-subunit ligand-receptor complexes",
        "journal": "Nat Protoc",
        "volume": "15",
        "issue": "4",
        "pages": "1484-1506",
        "doi": "10.1038/s41596-020-0292-x",
        "pmid": "32103204",
        "url": "https://pubmed.ncbi.nlm.nih.gov/32103204/",
    },
    {
        "cite_key": "Jin2021",
        "authors": [
            "Jin S", "Guerrero-Juarez CF", "Zhang L", "Chang I", "Ramos R",
            "Kuan CH", "Myung P", "Plikus MV", "Nie Q",
        ],
        "year": "2021",
        "title": "Inference and analysis of cell-cell communication using CellChat",
        "journal": "Nat Commun",
        "volume": "12",
        "issue": "1",
        "pages": "1088",
        "doi": "10.1038/s41467-021-21246-9",
        "pmid": "33597522",
        "url": "https://pubmed.ncbi.nlm.nih.gov/33597522/",
    },
    {
        "cite_key": "Newman2019",
        "authors": [
            "Newman AM", "Steen CB", "Liu CL", "Gentles AJ", "Chaudhuri AA", "Scherer F",
            "Khodadoust MS", "Esfahani MS", "Luca BA", "Steiner D", "Diehn M", "Alizadeh AA",
        ],
        "year": "2019",
        "title": "Determining cell type abundance and expression from bulk tissues with digital cytometry",
        "journal": "Nat Biotechnol",
        "volume": "37",
        "issue": "7",
        "pages": "773-782",
        "doi": "10.1038/s41587-019-0114-2",
        "pmid": "31061481",
        "url": "https://pubmed.ncbi.nlm.nih.gov/31061481/",
    },
    {
        "cite_key": "Wu2026",
        "authors": ["Wu Y", "Zhang RQ", "Sun B", "Chen GY", "Xu F", "Ying SM"],
        "year": "2026",
        "title": "IL-5 CAR-T cell therapy induces effective remission in hypereosinophilic disorders",
        "journal": "J Hematol Oncol",
        "volume": "19",
        "issue": "1",
        "pages": "18",
        "doi": "10.1186/s13045-026-01782-x",
        "pmid": "41689037",
        "url": "https://pubmed.ncbi.nlm.nih.gov/41689037/",
    },
    {
        "cite_key": "Tefft2025",
        "authors": [
            "Tefft K", "Wang A", "Reinstein ZZ", "Zhang Y", "Pillai A", "Hwang S",
            "Ng S", "Cho RJ", "Cheng JB", "Kuang FL", "King B", "Choi J",
        ],
        "year": "2025",
        "title": "Cellular profiling identifies targetable T cell phenotypes in lymphocytic variant hypereosinophilic syndrome",
        "journal": "J Clin Invest",
        "volume": "135",
        "issue": "21",
        "pages": "e190853",
        "doi": "10.1172/JCI190853",
        "pmid": "41178717",
        "url": "https://pubmed.ncbi.nlm.nih.gov/41178717/",
    },
    {
        "cite_key": "Wang2020",
        "authors": ["Wang W", "Ma J", "Sun X", "Ba W", "Meng X", "Zhu Y", "Leng L", "Li C"],
        "year": "2020",
        "title": "A systems biology approach for defining the potential molecular framework of idiopathic hypereosinophilic syndrome with cutaneous involvement",
        "journal": "Biochem Biophys Res Commun",
        "volume": "524",
        "issue": "3",
        "pages": "567-574",
        "doi": "10.1016/j.bbrc.2020.01.131",
        "pmid": "32019674",
        "url": "https://pubmed.ncbi.nlm.nih.gov/32019674/",
    },
    {
        "cite_key": "Soman2017",
        "authors": [
            "Soman KV", "Stafford SJ", "Pazdrak K", "Wu Z", "Luo X",
            "White WI", "Wiktorowicz JE", "Calhoun WJ", "Kurosky A",
        ],
        "year": "2017",
        "title": "Activation of human peripheral blood eosinophils by cytokines in a comparative time-course proteomic/phosphoproteomic study",
        "journal": "J Proteome Res",
        "volume": "16",
        "issue": "8",
        "pages": "2663-2679",
        "doi": "10.1021/acs.jproteome.6b00367",
        "pmid": "28679203",
        "url": "https://pubmed.ncbi.nlm.nih.gov/28679203/",
    },
    {
        "cite_key": "Dierks2025",
        "authors": [
            "Dierks C", "Tober-Lau P", "Veletzky L", "Wang Z", "Zuhlke B", "Ludwig D",
            "Niewienda A", "Freiwald A", "Bardtke L", "Kroneberg P", "Stelzl D", "Hergeth J",
            "Manego RZ", "Mombo-Ngoma G", "Agnandji ST", "Adegnika AA", "Mulleder M",
            "Ramharter M", "Ralser M", "Kurth F",
        ],
        "year": "2025",
        "title": "Plasma proteomics analysis of human host response to Loa loa",
        "journal": "J Infect Dis",
        "volume": "232",
        "issue": "3",
        "pages": "e383-e392",
        "doi": "10.1093/infdis/jiaf344",
        "pmid": "40673672",
        "url": "https://pubmed.ncbi.nlm.nih.gov/40673672/",
    },
    {
        "cite_key": "Griesbaum2025",
        "authors": [
            "Griesbaum L", "Weusthof C", "Sauer T", "Gemoll T", "Weirich G",
            "Klimek L", "Petry J", "Dezfouli AB", "Shoykhet M", "Wollenberg B",
        ],
        "year": "2025",
        "title": "The HL-60 clone 15 cell line as a model for leukocyte migration-possibilities and limitations",
        "journal": "Front Immunol",
        "volume": "16",
        "issue": "",
        "pages": "1515993",
        "doi": "10.3389/fimmu.2025.1515993",
        "pmid": "40496865",
        "url": "https://pubmed.ncbi.nlm.nih.gov/40496865/",
    },
    {
        "cite_key": "VazquezMera2024",
        "authors": [
            "Vazquez-Mera S", "Miguens-Suarez P", "Martelo-Vidal L", "Rivas-Lopez S",
            "Uller L", "Bravo SB", "Dominguez-Arca V", "Munoz X", "Gonzalez-Barcala FJ",
            "Nieto Fontarigo JJ", "Salgado FJ",
        ],
        "year": "2024",
        "title": "Signature proteins in small extracellular vesicles of granulocytes and CD4+ T-cell subpopulations identified by comparative proteomic analysis",
        "journal": "Int J Mol Sci",
        "volume": "25",
        "issue": "19",
        "pages": "10848",
        "doi": "10.3390/ijms251910848",
        "pmid": "39409176",
        "url": "https://pubmed.ncbi.nlm.nih.gov/39409176/",
    },
    {
        "cite_key": "MolinaJimenez2023",
        "authors": [
            "Molina-Jimenez F", "Ugalde-Trivino L", "Arias-Gonzalez L", "Relano-Ruperez C",
            "Casabona S", "Perez-Fernandez MT", "Martin-Dominguez V", "Fernandez-Pacheco J",
            "Laserna-Mendieta EJ", "Munoz-Hernandez P", "Arias-Arias A", "Cano A",
            "Munoz J", "Lucendo AJ", "Santander C", "Majano P",
        ],
        "year": "2023",
        "title": "Proteomic analysis of the esophageal epithelium reveals key features of eosinophilic esophagitis pathophysiology",
        "journal": "Allergy",
        "volume": "78",
        "issue": "10",
        "pages": "2732-2744",
        "doi": "10.1111/all.15779",
        "pmid": "37287363",
        "url": "https://pubmed.ncbi.nlm.nih.gov/37287363/",
    },
]


def author_to_ris(a: str) -> str:
    parts = a.rsplit(" ", 1)
    if len(parts) == 2 and parts[1].isalpha():
        inits = " ".join(f"{ch}." for ch in parts[1])
        return f"{parts[0]}, {inits}"
    return a


def first_author_surname(rec: dict[str, Any]) -> str:
    if not rec["authors"]:
        return rec["cite_key"]
    a0 = rec["authors"][0]
    parts = a0.rsplit(" ", 1)
    return parts[0] if len(parts) == 2 else a0


def format_vancouver_ref(rec: dict[str, Any], num: int) -> str:
    aus = rec["authors"]
    au_str = (", ".join(aus[:3]) + ", et al") if len(aus) > 6 else ", ".join(aus)
    vol_part = rec["volume"]
    if rec.get("issue"):
        vol_part = f"{vol_part}({rec['issue']})"
    loc = f"{vol_part}:{rec['pages']}" if (vol_part and rec.get("pages")) else (vol_part or rec.get("pages", ""))
    if not loc and rec.get("doi"):
        loc = f"doi:{rec['doi']}"
    elif rec.get("doi") and not rec.get("pages"):
        loc = f"{loc}. doi:{rec['doi']}" if loc else f"doi:{rec['doi']}"
    return f"{num}. {au_str}. {rec['title']}. {rec['journal']}. {rec['year']};{loc}."


def main() -> None:
    base_refs: list[dict[str, Any]] = json.loads((MS_DIR / "references_verified.json").read_text(encoding="utf-8"))
    existing_keys = {r["cite_key"] for r in base_refs}
    merged = list(base_refs)
    for nr in NEW_VERIFIED_REFS:
        if nr["cite_key"] not in existing_keys:
            merged.append(dict(nr))
            existing_keys.add(nr["cite_key"])

    # Assign sequential ref_num & disambiguated EndNote CWYW temporary citation tags
    seen_sy: dict[tuple[str, str], int] = {}
    for idx, r in enumerate(merged, start=1):
        r["ref_num"] = idx
        r["first_surname"] = first_author_surname(r)
        k = (r["first_surname"], str(r["year"]))
        seen_sy[k] = seen_sy.get(k, 0) + 1

    for r in merged:
        idx = r["ref_num"]
        title_words = [
            w for w in re.findall(r"[A-Za-z]{4,}", r["title"])
            if w.lower() not in ("with", "from", "that", "this", "into", "over", "human", "blood", "cell", "cells")
        ]
        kw = title_words[0] if title_words else r["cite_key"]
        r["endnote_temp_cite"] = f"{{{r['first_surname']}, {r['year']} #{idx}}}"
        r["endnote_label_cite"] = f"{{{r['first_surname']}, {r['year']}, {kw}}}"
        r["vancouver_formatted"] = format_vancouver_ref(r, idx)
        k = (r["first_surname"], str(r["year"]))
        r["endnote_cwyw"] = f"{{{r['first_surname']}, {r['year']}}}" if seen_sy[k] == 1 else r["endnote_label_cite"]

    (MS_DIR / "references_expanded_verified.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export RIS
    ris_lines: list[str] = []
    for r in merged:
        ris_lines.append("TY  - JOUR")
        ris_lines.append(f"ID  - {r['ref_num']}")
        for au in r["authors"]:
            ris_lines.append(f"AU  - {author_to_ris(au)}")
        ris_lines.append(f"PY  - {r['year']}")
        ris_lines.append(f"TI  - {r['title']}")
        ris_lines.append(f"JO  - {r['journal']}")
        ris_lines.append(f"T2  - {r['journal']}")
        if r.get("volume"):
            ris_lines.append(f"VL  - {r['volume']}")
        if r.get("issue"):
            ris_lines.append(f"IS  - {r['issue']}")
        if r.get("pages"):
            pg = str(r["pages"]).split("-")
            ris_lines.append(f"SP  - {pg[0].strip()}")
            if len(pg) > 1 and pg[1].strip():
                ris_lines.append(f"EP  - {pg[1].strip()}")
        if r.get("doi"):
            ris_lines.append(f"DO  - {r['doi']}")
        if r.get("pmid"):
            ris_lines.append(f"AN  - {r['pmid']}")
            ris_lines.append(f"C2  - PMID:{r['pmid']}")
        if r.get("url"):
            ris_lines.append(f"UR  - {r['url']}")
        ris_lines.append(f"LB  - {r['cite_key']}")
        ris_lines.append("ER  - ")
        ris_lines.append("")
    (MS_DIR / "EOS_Framework_References.ris").write_text("\n".join(ris_lines), encoding="utf-8")

    # Export EndNote native .enw
    enw_lines: list[str] = []
    for r in merged:
        enw_lines.append("%0 Journal Article")
        for au in r["authors"]:
            enw_lines.append(f"%A {author_to_ris(au)}")
        enw_lines.append(f"%D {r['year']}")
        enw_lines.append(f"%T {r['title']}")
        enw_lines.append(f"%J {r['journal']}")
        if r.get("volume"):
            enw_lines.append(f"%V {r['volume']}")
        if r.get("issue"):
            enw_lines.append(f"%N {r['issue']}")
        if r.get("pages"):
            enw_lines.append(f"%P {r['pages']}")
        if r.get("doi"):
            enw_lines.append(f"%R {r['doi']}")
        if r.get("pmid"):
            enw_lines.append(f"%M {r['pmid']}")
        if r.get("url"):
            enw_lines.append(f"%U {r['url']}")
        enw_lines.append(f"%F {r['cite_key']}")
        enw_lines.append("")
    (MS_DIR / "EOS_Framework_References.enw").write_text("\n".join(enw_lines), encoding="utf-8")

    print(f"Exported {len(merged)} verified references to manuscript/EOS_Framework_References.{{ris,enw}}", flush=True)
    for r in merged[-14:]:
        print(f"  [{r['ref_num']}] {r['endnote_cwyw']} -> {r['vancouver_formatted']}", flush=True)


if __name__ == "__main__":
    main()
