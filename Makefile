EXEC = pipenv run
PYTHON = $(EXEC) python

run:
	$(EXEC) fastapi dev api/main.py

test:
	$(EXEC) pytest tests/ -v
