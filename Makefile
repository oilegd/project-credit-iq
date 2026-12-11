# Convenience targets (GNU make). Windows users: see README for PowerShell equivalents.
PY ?= python

.PHONY: install inspect prepare horizon planted pd_models survival loss_pricing explanations pricing_game twin volatile_years train evaluate reports pipeline test lint format app synthetic notebooks clean

install:
	$(PY) -m pip install -e ".[dev,tda]"

inspect:
	$(PY) scripts/inspect_data.py

prepare:
	$(PY) scripts/prepare_data.py

horizon:
	$(PY) scripts/build_horizon_data.py

planted:
	$(PY) scripts/run_planted_truth.py

# Stage 2. Needs the extra dependencies: pip install -e ".[models]"
pd_models:
	$(PY) scripts/build_pd_models.py

# Stage 4. Run after pd_models, which it compares with at 12 months.
survival:
	$(PY) scripts/build_survival.py

# Stage 5. Run after survival, whose hazards it uses; needs the Treasury files in data/external.
loss_pricing:
	$(PY) scripts/build_loss_pricing.py

# Stage 3. Run after pd_models, whose four models it explains.
explanations:
	$(PY) scripts/build_explanations.py

# Stage 6. Run after loss_pricing, whose LGD it uses, and survival, whose two hazard models compete.
pricing_game:
	$(PY) scripts/build_pricing_game.py

# Stage 7. Run after survival, whose logit draws the twin's outcomes. The twin stays local
# (data/synthetic/twin is not committed).
twin:
	$(PY) scripts/build_twin.py

# Stage 8. Run after loss_pricing and survival, as pricing_game; needs the Treasury and FRED
# files in data/external.
volatile_years:
	$(PY) scripts/build_volatile_years.py

train:
	$(PY) scripts/train_model.py --feature-set all

evaluate:
	$(PY) scripts/evaluate_model.py --feature-set all

reports:
	$(PY) scripts/generate_reports.py

# The original model's steps, then the build's stages in an order that respects their
# inputs. The twin comes last: its script exits with an error after writing its outputs while
# the copulas' planted-truth check fails (Build Record W34, Q2), and make stops there.
pipeline: inspect prepare train evaluate reports horizon planted pd_models survival loss_pricing explanations pricing_game volatile_years twin

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check . --fix

app:
	streamlit run app/streamlit_app.py

synthetic:
	$(PY) scripts/inspect_data.py --synthetic
	$(PY) scripts/prepare_data.py --synthetic
	$(PY) scripts/train_model.py --synthetic --feature-set all
	$(PY) scripts/evaluate_model.py --synthetic --feature-set all --bootstrap-reps 50
	$(PY) scripts/generate_reports.py --synthetic
	$(PY) scripts/build_horizon_data.py --synthetic

notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

clean:
	rm -rf data/interim/* data/processed/* data/synthetic/* models/applicant models/origination reports/metrics/*
