# Clasificador de Basura con IA

Clasifica residuos (cartón, vidrio, metal, papel, plástico y basura común) usando MobileNetV2 y Streamlit.

## Estructura
- src/
  - config.py
  - data.py
  - model.py
  - train.py
  - evaluate.py
- models/ (aqu? se guarda el modelo entrenado)
- data/trashnet/ (subcarpetas: cardboard, glass, metal, paper, plastic, trash)
- app.py (interfaz web en Streamlit)

## Uso r?pido
1) Crear y activar el entorno virtual:
   python -m venv venv
   venv\Scripts\activate
2) Instalar dependencias:
   pip install -r requirements.txt
3) Colocar el dataset en data/trashnet/ con sus subcarpetas.
4) Entrenar el modelo:
   python -m src.train
5) (Opcional) Evaluar:
   python -m src.evaluate
6) Ejecutar la app web:
   streamlit run app.py

Notas:
- El modelo se guarda como models/trashnet_mobilenetv2.keras
- Ajusta hiperparámetros en src/config.py si lo necesitas.

# ############################################################################################
- si tienes otras versiones de python

# PASO 1: Crear entorno con Python 3.11 (NO con 'python')
py -3.11 -m venv venv

# PASO 2: Activar (con política de ejecución temporal)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\activate

# PASO 3: Verificar que estás en Python 3.11
.\venv\Scripts\python --version
# Debe mostrar: Python 3.11.9

# PASO 4: Instalar dependencias
.\venv\Scripts\python -m pip install --upgrade pip
.\venv\Scripts\python -m pip install -r requirements.txt

# Si requirements.txt falla (por TensorFlow), instala manualmente:
.\venv\Scripts\python -m pip install tensorflow==2.13 numpy pandas matplotlib scikit-learn streamlit opencv-python pillow

# PASO 5: Entrenar modelo
.\venv\Scripts\python -m src.train

# PASO 6: Evaluar (opcional)
.\venv\Scripts\python -m src.evaluate

# PASO 7: Ejecutar app
.\venv\Scripts\python -m streamlit run app.py




# ##########################################################
# ABRES PowerShell y:
cd E:\UMSS\IA\Clasificacion de basura\Proyecto_IA
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\activate

# Verificas que todo está bien:
python --version  # Debe mostrar Python 3.11.x
pip list          # Muestra TensorFlow, Streamlit, etc.

# Trabajas normalmente:
python -m src.train          # Entrenar
python -m src.evaluate       # Evaluar
streamlit run app.py         # Ejecutar app web
