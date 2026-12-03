.PHONY: install format lint test docs module-pdfs help

install:  ## Install the package
	@bash scripts/install.sh $(args)

format:  ## Format the code
	@bash scripts/format.sh $(args)

lint:  ## Lint the code
	@bash scripts/lint.sh $(args)

test:  ## Run the tests
	@bash scripts/test.sh $(args)

docs:  ## Generate API docs (default: html for cfl+prb; e.g. args='pdf prb' or args='html cfl')
	@bash scripts/docs.sh $(args)

module-pdfs:  ## Generate per-module PDFs for cfl and prb
	@poetry run python scripts/generate_module_pdfs.py

help:
	@bash scripts/help.sh
