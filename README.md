\# Multi-Agent Research Assistant



Ask a research question and get a short report with cited sources. Five agents work in sequence:



| Agent | Job |

|---|---|

| Planner | Splits the question into search queries |

| Researcher | Searches the web (DuckDuckGo, Wikipedia as fallback) and collects page text |

| Summarizer | Writes a short note for each source |

| Fact-Checker | Extracts claims, then verifies them against the source text in a separate step |

| Writer | Writes a cited report from supported and weak claims |



Claims without a valid citation are marked unsupported by code. The source list is also added by code.



\## Setup



```

python -m pip install -r requirements.txt

copy .env.example .env

```



Add your key from https://aistudio.google.com/apikey to `.env`:



```

GEMINI\_API\_KEY=AQ.Ab8RN6JatHT7VF71OLUlEPwdu-oQ7PovvnpgcodJ66Buql4q\_A

GEMINI\_MODEL=gemini-3.5-flash-lite

```



\## Usage



```

python main.py "How do RAG systems reduce hallucinations?"

python main.py "test" --mock

python -m streamlit run app.py

python -m pytest -q

```



`--mock` needs no API key and returns fake model answers (web search still runs).



\## Evaluation



Model: <your GEMINI\_MODEL value>



\### End-to-end (20 AI/ML questions, `python run\_eval.py`)



| Metric | Result |

|---|---|

| Average time per question | 20.3 s |

| Claims checked | 69 |

| Claims judged supported by source text | 69/69 |



\### Fact-checker test (`python eval\_factcheck.py`)



| Metric | Result |

|---|---|

| True claims marked supported | 20/20 |

| False claims not marked supported | 20/20 |

| False claims marked unsupported | 19/20 |



The one miss: a claim swapping the train and test folds in k-fold cross-validation was judged "weak" rather than "unsupported".



\## Limitations



\- The fact-checker test set is small, hand-written and uses short passages.

\- The grounding score is model-judged. It measures support from the retrieved text, not factual accuracy.

\- Claims are drawn from summaries of the same sources, which favours high grounding scores.

\- Only the first 2,500 characters of each source are used.

\- Weak claims are still included in reports, labelled "limited evidence".



\## Project structure



```

app.py              Streamlit UI

main.py             Command-line entry point

run\_eval.py         20-question evaluation

eval\_factcheck.py   True/false claim test

src/                Agents, pipeline, model client, search tools

tests/              Offline tests

```





