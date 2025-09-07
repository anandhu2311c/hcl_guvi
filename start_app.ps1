#!/usr/bin/env pwsh
# PowerShell script to start the AI Interview Coach

Write-Host "🤖 Starting AI Interview Coach..." -ForegroundColor Green
Write-Host ""

# Check if virtual environment exists
if (-not (Test-Path "venv")) {
    Write-Host "❌ Virtual environment not found!" -ForegroundColor Red
    Write-Host "Please run: python -m venv venv" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Cyan
& ".\venv\Scripts\Activate.ps1"

if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Could not activate virtual environment" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "✅ Virtual environment activated" -ForegroundColor Green

# Check if .env file exists and has API key
if (-not (Test-Path ".env")) {
    Write-Host "⚠️  Warning: .env file not found!" -ForegroundColor Yellow
    Write-Host "Please create .env file with your GROQ_API_KEY" -ForegroundColor Yellow
}

# Start the Streamlit app
Write-Host "🚀 Starting Streamlit application..." -ForegroundColor Green
Write-Host ""

streamlit run app.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Error starting application" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}
