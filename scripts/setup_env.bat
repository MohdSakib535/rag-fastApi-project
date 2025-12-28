@REM @echo off
@REM REM Setup script for Windows

@REM echo Setting up RAG project environment...

@REM REM Create virtual environment
@REM python -m venv venv

@REM REM Activate virtual environment
@REM call venv\Scripts\activate.bat

@REM REM Upgrade pip
@REM python -m pip install --upgrade pip

@REM REM Install dependencies
@REM pip install -r requirements.txt

@REM REM Create necessary directories
@REM if not exist "data\raw" mkdir data\raw
@REM if not exist "data\processed" mkdir data\processed
@REM if not exist "data\vector_store" mkdir data\vector_store
@REM if not exist "logs" mkdir logs

@REM REM Copy .env.example to .env if it doesn't exist
@REM if not exist .env (
@REM     echo # OpenAI API Configuration > .env
@REM     echo OPENAI_API_KEY=your_openai_api_key_here >> .env
@REM     echo. >> .env
@REM     echo # Application Configuration >> .env
@REM     echo APP_NAME=RAG Application >> .env
@REM     echo APP_ENV=development >> .env
@REM     echo DEBUG=true >> .env
@REM     echo LOG_LEVEL=INFO >> .env
@REM     echo Created .env file
@REM     echo Please edit .env and add your API keys
@REM )

@REM echo Setup complete!
@REM echo To activate the virtual environment, run: venv\Scripts\activate.bat

