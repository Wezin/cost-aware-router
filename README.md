# cost-aware-router

An online router that picks which of 11 LLMs should answer each question, learning only from the results of the models it chooses. The proposed method, constrained Thompson sampling (CTS), keeps answer quality at or above a target while spending as little as possible. For example, it reaches 0.71 quality at about 25% of the cost of always using GPT-4

Full details in project report

**Features**:

- Data pipline for RouterBench: download, prompt parsing, sentence embeddings, PCA
- Replay simulator with sparse and noisy feedback
- Baselines (always-best, always-cheapest, always-Yi, random, oracle), Thompson sampling, and CTS
- Experiments: quality-target sweep, Beta sweep, rare/noisy feedback, routing analysis

**Tools**: Python, NumPy, pandas, scikit-learn (PCA), sentence-transformers, matplotlib, Jupyter

**Setup**:

1. git clone https://github.com/Wezin/cost-aware-router.git
2. cd cost-aware-router
3. python -m venv .venv

- Windows (PowerShell): .venv\Scripts\Activate.ps1
- macOS / Linux: source .venv/bin/activate

4. pip install -r requirements.txt

**How to run:**

1. python scripts/download_data.py

- downloads RouterBench (~100 MB) into data/

2. python scripts/compute_embedding.py

- embed all questions once (~5 minutes on CPU)

3. jupyter lab

**Notebooks**:

- notebooks/01_explore_data.ipynb
  - Exploratory scratch notebooks(first look at the data/early tests)
- notebooks/02_pipline.ipynb
  - The full pipline from data to routers
- notebooks/03_experiments.ipynb
  - Most detailed notebook, includes both pipline and experiments and table

**Project Structure:**

- data/ | download data and embeddings (not part of commit)
- figures/ | store figures used in the report
- notebooks/ | the three notebooks listed above
- scripts/ | download_data.py, compute_embedding.py
- src/cost_aware_llm_router/
  - data.py | loading, prompt parsing, embedding text
  - features.py | setup/stream split and PCA
  - simulator.py | replay simulator, summaries, oracle
  - routers.py | baselines, Thompson sampling, CTS
