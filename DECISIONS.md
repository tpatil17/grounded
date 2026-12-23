# Decisions

Written by me, not by Claude Code. One entry per real choice. Keep each one short.

## Template

### D000: Title of the decision
- **Phase:**
- **Decision:** what I chose
- **Alternatives considered:** what else I could have done
- **Evidence:** the eval numbers or test results that backed it (link the results file)
- **Tradeoff:** what this costs (latency, complexity, money)
- **Would revisit if:**

---

## Entries

### D001: Corpus choice
- **Phase:** 0
- **Decision:** Use a hybrid set of questions 23 self written and 112 from FinanceBench, only those questions that are based on 10-k filings everything else is out of scope.
- **Alternatives considered:** Write all about 80 questions by my self covering a range of 8 distinct question types: numeric, table, qualitative, lookup, compare, derived, unaswerable, multi_doc. The current set contains 23 self written questions than fall into aforementioned 8 categories.
- **Evidence:** 10-k filings by public companies.
- **Tradeoff:** Using LLM as a judge requires the judge itself to be tweaked so eval has to be human verified.
- **Would revisit if:**

### D002: LLM choice and embedding choice
- **Phase:** 1
- **Decision:** Using api based embedding via openai as I do not prefer downloading any models, Openai for llm calls and anthropic for llm as a judge. Both are basic tears of their respective families to minimise costs.
- **Alternatives considered:** Download opensource models such as qwen 3.5 via ollama and embed using a local llm. Computer resources are a constraint.
- **Tradeoff:** Local open source models would have been cheaper (free) and faster, companies can depriciate older cheaper models.
- **Would revisit if:** other options open up and budget is increased or priorities are changed
