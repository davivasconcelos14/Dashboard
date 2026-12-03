@echo off
title Dashboard Titanic - Davi Duarte Vasconcelos
cd /d "%~dp0"
echo.
echo  ================================================
echo    Dashboard Titanic
echo    Abrindo em http://localhost:8501
echo    Para encerrar, feche esta janela.
echo  ================================================
echo.
python -c "import streamlit, sklearn, plotly" 2>nul || python -m pip install -r requirements.txt
start "" /min cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8501"
python -m streamlit run app.py --server.port 8501
pause
