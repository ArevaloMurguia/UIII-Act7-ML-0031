# =====================================================
# UIII ACT. 7: PREDICCION DEL RITMO CARDIACO
# Aprendizaje Supervisado - Regresion Lineal
# Alumno: Arevalo Rafael
# NC: 0031
# Num. List.: 3
# =====================================================

# 1. IMPORTAR LIBRERIAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2. CREAR LOS DATOS
np.random.seed(42)

# Minutos de ejercicio
minutos = np.arange(1, 31)

# Ritmo cardiaco simulado
ritmo_cardiaco = (
    70 + 1.5 * minutos +
    np.random.normal(0, 3, 30)
)

# Crear tabla
datos = pd.DataFrame({
    'Minutos_Ejercicio': minutos,
    'Ritmo_Cardiaco': ritmo_cardiaco
})

print("DATOS DE EJERCICIO Y RITMO CARDIACO:")
print(datos.head())

# 3. SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Minutos_Ejercicio']]
y = datos['Ritmo_Cardiaco']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6. EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print("\nRESULTADOS DEL MODELO:")
print(f"MSE: {mse:.2f}")
print(f"R2: {r2:.3f}")

print(
    f"Formula: Ritmo cardiaco = "
    f"{modelo.intercept_:.2f} + "
    f"{modelo.coef_[0]:.2f} * Minutos"
)

# 7. PREDECIR UN CASO NUEVO
nuevos_minutos = np.array([[15]])
ritmo_predicho = modelo.predict(nuevos_minutos)

print("\nNUEVA PREDICCION:")
print(
    f"Para 15 minutos de ejercicio, "
    f"el modelo estima {ritmo_predicho[0]:.2f} "
    f"latidos por minuto."
)

# 8. VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Datos de entrenamiento
sns.scatterplot(
    x=X_train['Minutos_Ejercicio'],
    y=y_train,
    color='blue',
    s=80,
    label='Entrenamiento'
)

# Datos de prueba
sns.scatterplot(
    x=X_test['Minutos_Ejercicio'],
    y=y_test,
    color='red',
    s=80,
    marker='X',
    label='Prueba'
)

# Linea de regresion
x_linea = np.linspace(1, 30, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)

plt.plot(
    x_linea,
    y_linea,
    color='green',
    linewidth=2,
    label='Linea del modelo'
)

# Nueva prediccion
plt.scatter(
    15,
    ritmo_predicho,
    color='orange',
    s=150,
    marker='*',
    label='Nueva prediccion'
)

plt.title('Prediccion del Ritmo Cardiaco')
plt.xlabel('Minutos de ejercicio')
plt.ylabel('Ritmo cardiaco (latidos por minuto)')
plt.legend()
plt.tight_layout()

# Guardar grafica
plt.savefig('Resultados-0031/grafica_ritmo_cardiaco_0031.png')

plt.show()

print("-*-*-*-*-* Arevalo Rafael NC:0031 -*-*-*-*-*-")