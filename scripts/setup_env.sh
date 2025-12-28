# #!/bin/bash

# # Setup script for the RAG project

# echo "Setting up RAG project environment..."

# # Create virtual environment
# python3 -m venv venv

# # Activate virtual environment
# source venv/bin/activate

# # Upgrade pip
# pip install --upgrade pip

# # Install dependencies
# pip install -r requirements.txt

# # Create necessary directories
# mkdir -p data/raw data/processed data/vector_store logs

# # Copy .env.example to .env if it doesn't exist
# if [ ! -f .env ]; then
#     cp .env.example .env
#     echo "Created .env file from .env.example"
#     echo "Please edit .env and add your API keys"
# fi

# echo "Setup complete!"
# echo "To activate the virtual environment, run: source venv/bin/activate"

