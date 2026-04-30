import streamlit as st
import pandas as pd
import plotly.express as px 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="Dashboard Deportivo", layout="wide")

st.title("Dashboard de Deportistas en Eventos Internacionales")
st.write("Análisis de desempeño deportivo para el IPD")

# -------------------------
# Cargar datos
# -------------------------
archivo = r"C:\Users\Carolina\Desktop\PC1_DYAE\Data_DeportistasEventos_0.csv"

@st.cache_data
def cargar_datos():
    try:
        df = pd.read_csv(
            archivo,
            sep=";",            
            encoding="latin1",
            engine="python",
            on_bad_lines="skip"
        )
    except Exception as e:
        st.error(f"Error al cargar datos: {e}")
        return pd.DataFrame()

    df.columns = df.columns.str.strip()
    df = df.drop_duplicates()
    df = df.dropna(how="all")

    # Corregir caracteres
    if "DEPORTISTA" in df.columns:
        df["DEPORTISTA"] = df["DEPORTISTA"].str.replace("¥", "Ñ")

    # -------------------------
    # NORMALIZAR PUESTO
    # -------------------------
    if "PUESTO" in df.columns:
        df["PUESTO"] = df["PUESTO"].astype(str).str.strip().str.upper()

        mapa = {
            "ORO": 1,
            "PLATA": 2,
            "BRONCE": 3
        }

        df["PUESTO_NUM"] = df["PUESTO"].replace(mapa)
        df["PUESTO_NUM"] = pd.to_numeric(df["PUESTO_NUM"], errors="coerce")

        df["MEDALLA"] = df["PUESTO_NUM"].map({
            1: "Oro",
            2: "Plata",
            3: "Bronce"
        })
        
        # Crear la variable objetivo: 1 si obtuvo medalla, 0 de lo contrario
        medals_list = ['ORO', 'PLATA', 'BRONCE']
        df['TIENE_MEDALLA'] = df['PUESTO'].apply(lambda x: 1 if str(x).strip().upper() in medals_list else 0)

    # Fechas
    for col in ["FECHA_INICIO", "FECHA_FIN"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="%Y%m%d", errors="coerce")

    return df

df = cargar_datos()

if df.empty:
    st.warning("No se pudieron cargar datos.")
    st.stop()

# -------------------------
# KPIs
# -------------------------
st.subheader("Indicadores deportivos")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Deportistas únicos", df["DEPORTISTA"].nunique())
col2.metric("Eventos", df["EVENTO"].nunique())
col3.metric("Federaciones", df["FEDERACION"].nunique())
col4.metric("Países", df["PAIS_EVENTO"].nunique())

# -------------------------
# FILTROS
# -------------------------
st.sidebar.header("Filtros")

columna_filtro = st.sidebar.selectbox("Selecciona una columna", df.columns)

valores = df[columna_filtro].dropna().astype(str).unique().tolist()
valores.sort()

valor_seleccionado = st.sidebar.multiselect(
    f"Filtrar por {columna_filtro}",
    valores
)

df_filtrado = df[df[columna_filtro].astype(str).isin(valor_seleccionado)] if valor_seleccionado else df.copy()

st.subheader("Datos filtrados")
st.dataframe(df_filtrado, use_container_width=True)

# -------------------------
# FEDERACIÓN
# -------------------------
st.subheader("Participación por federación")

fed = df_filtrado["FEDERACION"].value_counts().reset_index()
fed.columns = ["Federación", "Cantidad"]

st.plotly_chart(
    px.bar(fed.head(10), x="Federación", y="Cantidad", text_auto=True),
    use_container_width=True
)

# -------------------------
# PAÍS
# -------------------------
st.subheader("Participación por país")

pais = df_filtrado["PAIS_EVENTO"].value_counts().reset_index()
pais.columns = ["País", "Cantidad"]

st.plotly_chart(
    px.pie(pais.head(10), names="País", values="Cantidad"),
    use_container_width=True
)

# -------------------------
# EVENTOS
# -------------------------
st.subheader("Top eventos con mayor participación")

eventos = df_filtrado["EVENTO"].value_counts().reset_index()
eventos.columns = ["Evento", "Cantidad"]

st.plotly_chart(
    px.bar(eventos.head(10), x="Evento", y="Cantidad", text_auto=True),
    use_container_width=True
)

# -------------------------
# MEDALLAS (CON COLORES)
# -------------------------
st.subheader("Medallas por federación")

if "PUESTO_NUM" in df_filtrado.columns:

    medallas = df_filtrado[df_filtrado["PUESTO_NUM"].isin([1,2,3])]

    medallas_dep = medallas.groupby(["FEDERACION", "MEDALLA"]).size().reset_index(name="Cantidad")

    fig = px.bar(
        medallas_dep,
        x="FEDERACION",
        y="Cantidad",
        color="MEDALLA",
        barmode="group",
        color_discrete_map={
            "Oro": "#FFD700",
            "Plata": "#C0C0C0",
            "Bronce": "#CD7F32"
        }
    )

    fig.update_layout(
        title="Distribución de medallas por federación",
        xaxis_title="Federación",
        yaxis_title="Cantidad de medallas"
    )

    st.plotly_chart(fig, use_container_width=True)

# -------------------------
# EVOLUCIÓN
# -------------------------
st.subheader("Evolución histórica")

if "FECHA_INICIO" in df_filtrado.columns:

    df_filtrado["AÑO"] = df_filtrado["FECHA_INICIO"].dt.year

    evolucion = df_filtrado["AÑO"].value_counts().sort_index().reset_index()
    evolucion.columns = ["Año", "Participaciones"]

    st.plotly_chart(
        px.line(evolucion, x="Año", y="Participaciones", markers=True),
        use_container_width=True
    )

# -------------------------
# DISTRIBUCIÓN DE PUESTOS
# -------------------------
if "PUESTO_NUM" in df_filtrado.columns:
    st.subheader("Distribución de posiciones")

    st.plotly_chart(
        px.histogram(df_filtrado, x="PUESTO_NUM"),
        use_container_width=True
    )

# -------------------------
# NUEVO: MODELOS DE CLASIFICACIÓN Y AGRUPAMIENTO
# -------------------------
st.subheader("Análisis Predictivo y de Agrupamiento")

if "TIENE_MEDALLA" in df_filtrado.columns:
    features = ['PAIS_EVENTO', 'ESPECIALIDAD', 'COLECTIVO']
    X = pd.get_dummies(df_filtrado[features], drop_first=True)
    y = df_filtrado['TIENE_MEDALLA']

    # Asegurarnos de que haya suficientes datos para entrenar
    if len(X) > 10 and y.nunique() > 1:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 1. Clasificación
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        acc_train = accuracy_score(y_train, y_pred_train)
        acc_test = accuracy_score(y_test, y_pred_test)

        mcol1, mcol2 = st.columns(2)
        mcol1.metric("Exactitud Entrenamiento", f"{acc_train:.4f}")
        mcol2.metric("Exactitud Prueba", f"{acc_test:.4f}")

        if acc_train > 0.90 and acc_test < 0.70:
            st.warning("Estado: **POSIBLE SOBREAJUSTE (Overfitting)**.")
        elif acc_train < 0.60 and acc_test < 0.60:
            st.warning("Estado: **POSIBLE SUBAJUSTE (Underfitting)**.")
        else:
            st.success("Estado: **MODELO BALANCEADO**.")

        fig_model = px.bar(
            x=['Entrenamiento', 'Prueba'],
            y=[acc_train, acc_test],
            text_auto='.4f',
            color=['#003366', '#d12626'],
            title="Comparativa de Rendimiento: Clasificación (Entrenamiento vs Prueba)"
        )
        fig_model.update_layout(
            xaxis_title="Conjunto de Datos",
            yaxis_title="Exactitud (Accuracy)",
            showlegend=False
        )
        st.plotly_chart(fig_model, use_container_width=True)

        # 2. Agrupamiento (Clustering)
        df_deportista = df_filtrado.groupby('DEPORTISTA').agg(
            TOTAL_EVENTOS=('ITEM', 'count'),
            TOTAL_MEDALLAS=('TIENE_MEDALLA', 'sum'),
            FEDERACION=('FEDERACION', 'first')
        ).reset_index()

        X_cluster = df_deportista[['TOTAL_EVENTOS', 'TOTAL_MEDALLAS']]
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_cluster)

        kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
        df_deportista['GRUPO_RENDIMIENTO'] = kmeans.fit_predict(X_scaled)
        
        # Asignación de nuevos nombres a los clústeres
        nombres_grupos = {
            0: "Élite",
            1: "En Desarrollo",
            2: "Eventual"
        }
        df_deportista['GRUPO_RENDIMIENTO'] = df_deportista['GRUPO_RENDIMIENTO'].map(nombres_grupos)

        fig_scatter = px.scatter(
            df_deportista, 
            x="TOTAL_EVENTOS", 
            y="TOTAL_MEDALLAS", 
            color="GRUPO_RENDIMIENTO", 
            title="Agrupamiento de Deportistas: Eventos vs. Medallas",
            hover_data=['DEPORTISTA'],
            labels={
                "TOTAL_EVENTOS": "Total de Eventos Participados",
                "TOTAL_MEDALLAS": "Total de Medallas Obtenidas"
            }
        )
        fig_scatter.update_layout(
            xaxis_title="Total de Eventos",
            yaxis_title="Total de Medallas"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    else:
        st.info("Filtra un mayor número de datos para poder aplicar los modelos.")

# -------------------------
# INTERPRETACIÓN
# -------------------------
st.subheader("Interpretación del desempeño")

try:
    top_evento = df_filtrado["EVENTO"].value_counts().idxmax()
    st.write(f"El evento con mayor participación es **{top_evento}**.")

    if "MEDALLA" in df_filtrado.columns:
        top_fed = df_filtrado[df_filtrado["MEDALLA"].notna()]["FEDERACION"].value_counts().idxmax()
        st.write(f"La federación con mejor desempeño es **{top_fed}**.")

    if "FECHA_INICIO" in df_filtrado.columns:
        top_anio = df_filtrado["AÑO"].value_counts().idxmax()
        st.write(f"El año con mayor actividad fue **{int(top_anio)}**.")

    st.write("""
    El análisis permite identificar las disciplinas más exitosas y los periodos de mayor participación,
    ayudando al IPD a tomar decisiones estratégicas en inversión deportiva.
    """)

except:
    st.write("No hay suficientes datos para generar interpretación.")