PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
JUPYTEXT ?= $(shell if [ -x .venv/bin/jupytext ]; then echo .venv/bin/jupytext; else echo jupytext; fi)
FLAKE8 ?= $(shell if [ -x .venv/bin/flake8 ]; then echo .venv/bin/flake8; else echo flake8; fi)
BLACK ?= $(shell if [ -x .venv/bin/black ]; then echo .venv/bin/black; else echo black; fi)

SRC := the_annotated_transformer.py
NOTEBOOK := AnnotatedTransformer.ipynb
SITE_HTML := docs/index.html

.PHONY: notebook execute site flake black setup clean

notebook: $(SRC)
	$(JUPYTEXT) --to ipynb --output $(NOTEBOOK) $(SRC)
	$(PYTHON) web_template/build_site.py --notebook $(NOTEBOOK) --only-prepare-colab-nb

execute: $(SRC)
	$(JUPYTEXT) --execute --to ipynb --output $(NOTEBOOK) $(SRC)
	$(PYTHON) web_template/build_site.py --notebook $(NOTEBOOK) --only-prepare-colab-nb

site: $(NOTEBOOK)
	$(PYTHON) web_template/build_site.py --notebook $(NOTEBOOK) --output $(SITE_HTML)

flake:
	$(FLAKE8) --show-source $(SRC)

black:
	$(BLACK) --line-length 79 $(SRC)

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m spacy download de_core_news_sm
	$(PYTHON) -m spacy download en_core_web_sm

clean:
	rm -f the_annotated_transformer.ipynb the_annotated_transformer.md
