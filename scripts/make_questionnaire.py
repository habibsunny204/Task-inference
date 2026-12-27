"""Render a blank study instrument. Requires pdflatex with geometry, xcolor and T1 fonts."""
import csv
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parents[1] / "user_study"
OPTIONS = [
    "one of two outcomes (yes/no type)",
    "one of several categories that have no order",
    "one of several ordered levels (a grade or rating); being one level off is better than being far off",
    "how many: a whole number of events or items",
    "a numeric amount, judged by its numeric error",
    "I am not sure",
]


def esc(s):
    for c in "_$#%&":
        s = s.replace(c, "\\" + c)
    return "".join((("" if i == 0 else ("``" if i % 2 else "''")) + x)
                   for i, x in enumerate(s.split('"')))


def choices():
    return r"\smallskip" + "\n" + "".join(
        r"\par\hangindent=18pt\makebox[18pt][l]{\textcolor{teal}{\bfseries " + str(i) + "}}" +
        esc(text) + "\n" for i, text in enumerate(OPTIONS, 1))


def render():
    with (HERE / "scenario_cards.csv").open(encoding="utf-8", newline="") as stream:
        items = list(csv.DictReader(stream))
    assert len(items) == 24
    src = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=20mm,top=18mm,bottom=20mm]{geometry}
\usepackage{xcolor}
\definecolor{ink}{HTML}{17314B}
\definecolor{teal}{HTML}{006A68}
\renewcommand{\familydefault}{\sfdefault}
\setlength\parindent{0pt}
\setlength\parskip{5pt}
\pagestyle{empty}
\newcommand{\head}[1]{\textcolor{teal}{\bfseries\small TASK INFERENCE\hfill QUESTIONNAIRE\quad / \quad\thepage}\par
{\LARGE\bfseries #1}\par\textcolor{teal}{\hrule height 1pt}\vspace{5pt}}
\newcommand{\sectiontitle}[1]{\par\medskip\textcolor{teal}{\large\bfseries #1}\par}
\begin{document}
\color{ink}\raggedright
\head{Questions about datasets}
\textbf{Blank research copy.} This document presents the scored items in the order used in the study.
It omits the consent and contact fields. The original form asked about years of machine learning experience and
frequency of AutoML use. This copy contains no participant data.
\sectiontitle{Instructions}
You will play the owner of 24 datasets. Each card tells you what you need. An automated system will ask you
one question per dataset. Answer as you would in real work. There are no trick questions.

First there is one practice question. It does not count.
\sectiontitle{Practice question}
You own the table ``loan\_applications''. You need the model to decide between the two outcomes; every case
gets exactly one of them.

The column ``approved'' of the table ``loan\_applications'' has 2 distinct text values (yes, no).
Before training a model, I need to know what you want to predict. Should the prediction be:
""" + choices() + r"""
\sectiontitle{How to read this copy}
The same six answer options appeared below every question in the same order.
Each item required one selection and allowed an optional written explanation.
The following pages show the cards and questions. A short questionnaire followed item 24.
"""
    for start in range(0, 24, 3):
        src += r"\newpage\head{Datasets " + f"{start+1} to {start+3}" + "}\n"
        for row in items[start:start+3]:
            src += (r"\sectiontitle{Dataset " + row["page"] + " of 24}\n" +
                    esc(row["scenario_card"]) + "\n\n" + esc(row["system_question"]) +
                    r"\par\smallskip\textcolor{teal}{\small Answer\quad 1\quad 2\quad 3\quad 4\quad 5\quad 6"
                    r"\hfill In your own words (optional)}\par\vfill" + "\n")
        src += r"{\small\textbf{Answer options}" + choices() + "}\n"
    return src + r"""
\newpage\head{About the questions}
\sectiontitle{Workload}
The archived form generator specifies 0 (very low) to 10 (very high). The original live settings
could not be independently checked.
\par\medskip\textbf{Mental demand}\par
How mentally demanding was the task?
\par\medskip\textbf{Effort}\par
How hard did you have to work to accomplish your level of performance?
\par\medskip\textbf{Frustration}\par
How insecure, discouraged, irritated, stressed and annoyed were you?
\sectiontitle{Agreement}
Rate each statement from 1 (strongly disagree) to 5 (strongly agree).
\par\medskip 1.\quad The questions were easy to answer.
\par\medskip 2.\quad I would rather answer such a question than have the system decide silently.
\sectiontitle{Number of questions}
I would accept at most \rule{12mm}{0.4pt} such questions per project.

Whole number, 0 or more.
\end{document}
"""


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "form.tex").write_text(render(), encoding="utf-8")
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "form.tex"],
                       cwd=tmp, check=True)
        (HERE / "questionnaire.pdf").write_bytes((work / "form.pdf").read_bytes())
