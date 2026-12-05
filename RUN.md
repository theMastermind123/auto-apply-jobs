# Running & Development Guide

## Setup

You need Python 3.11 or newer.

```sh
git clone <your-repository-url>
cd <your-project-directory>

python -m venv .venv

# Linux / macOS
. .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Make sure your API key and other required environment variables are configured before running the application.

## Running the Application

```sh
python main.py
```

## Tests

```sh
pytest
```

## Lint

```sh
ruff check .
```

## Credits

This project builds upon the original AIHawk open-source project.

See [CREDITS.md](CREDITS.md) for acknowledgments and attribution.