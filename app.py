import json
import os
from datetime import datetime
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# CONFIGURACIÓN DE PÁGINA
# ==========================================
st.set_page_config(
    page_title="KMS Soporte TI | Sistema de Gestión del Conocimiento",
    page_icon="🛡️",
    layout="wide"
)

DB_FILE = "kms_database.json"

# ==========================================
# BASE DOCUMENTAL INICIAL (LOS 10 ACTIVOS)
# ==========================================
INITIAL_ARTICLES = [
    {
        "id": "SOP-001",
        "titulo": "Protocolo de Alta de Nuevo Ingreso (Onboarding TI)",
        "categoria": "1. Gestión de Identidad y Accesos (IAM)",
        "subcategoria": "1.1 Ciclo de Vida (Onboarding / Offboarding)",
        "etiquetas": ["#onboarding", "#active-directory", "#correo"],
        "autor": "Técnico Soporte N1 (Ana López)",
        "aprobador": "Técnico Senior N2 (Carlos Ruiz)",
        "fecha_actualizacion": "01/12/2026",
        "criticidad": "Alta",
        "audiencia": "Uso Interno TI",
        "estado": "Publicado",
        "contenido": """Propósito: Estandarizar la creación de credenciales corporativas y preparación de equipo de cómputo para empleados de nuevo ingreso antes de su primer día laboral.
Prerrequisitos: Ticket aprobado por Recursos Humanos con al menos 48 horas de anticipación, incluyendo nombre completo, puesto, departamento y jefe directo.
Procedimiento Paso a Paso:
1. Creación en Active Directory (AD): Ingresar al controlador de dominio (DC-CORP01), abrir Usuarios y Equipos de Active Directory, ubicar la Unidad Organizativa (OU) del departamento correspondiente y crear el usuario bajo el formato nombre.apellido.
2. Asignación de grupos de seguridad: Agregar la cuenta a los grupos base (GRP-Empleados-General y GRP-VPN-Users) y al grupo específico de su área.
3. Aprovisionamiento de correo: Acceder al panel de administración de Microsoft 365, verificar la sincronización del usuario y asignar una licencia Business Standard.
4. Preparación de estación de trabajo: Desplegar la imagen corporativa estándar en la laptop asignada, instalar el cliente VPN y verificar que el antivirus corporativo reporte estado activo.
5. Entrega y validación: Generar una contraseña temporal con cambio obligatorio en el primer inicio de sesión y entregarla en sobre cerrado al nuevo colaborador."""
    },
    {
        "id": "SOP-002",
        "titulo": "Matriz de Asignación de Permisos y Roles en el Sistema ERP",
        "categoria": "1. Gestión de Identidad y Accesos (IAM)",
        "subcategoria": "1.2 Autenticación y Permisos",
        "etiquetas": ["#permisos", "#active-directory", "#onboarding"],
        "autor": "Técnico Soporte N1 (Luis Pérez)",
        "aprobador": "Técnico Senior N2 (Carlos Ruiz)",
        "fecha_actualizacion": "02/12/2026",
        "criticidad": "Alta",
        "audiencia": "Uso Interno TI",
        "estado": "Publicado",
        "contenido": """Propósito: Definir los perfiles exactos de acceso dentro del ERP corporativo según el puesto del solicitante, evitando privilegios excesivos o retrasos por consultas al personal Senior.
Procedimiento Paso a Paso:
1. Validar autorización: Confirmar que el ticket cuente con la firma digital del gerente del área solicitante.
2. Identificar perfil en matriz: Ingresar al módulo Administración > Seguridad > Roles de Usuario en el ERP y asignar únicamente el rol correspondiente:
  - Auxiliar Contable / Facturación: Perfil FIN-OPERATIVO (lectura y emisión de facturas; sin permiso de cancelación).
  - Gerente de Área: Perfil MGR-APROBADOR (lectura global de su centro de costos y autorización de órdenes de compra).
  - Almacén y Logística: Perfil LOG-INVENTARIO (entradas, salidas y consulta de existencias).
  - Ventas: Perfil COM-COTIZADOR (creación de cotizaciones y consulta de catálogo de clientes).
3. Pruebas de acceso: Solicitar al usuario que inicie sesión y confirme que visualiza los módulos autorizados sin errores de permiso denegado (ERR-403)."""
    },
    {
        "id": "SOP-003",
        "titulo": "Procedimiento de Baja de Personal y Revocación de Accesos (Offboarding)",
        "categoria": "1. Gestión de Identidad y Accesos (IAM)",
        "subcategoria": "1.1 Ciclo de Vida (Onboarding / Offboarding)",
        "etiquetas": ["#offboarding", "#bajas", "#active-directory", "#correo"],
        "autor": "Técnico Soporte N1 (Ana López)",
        "aprobador": "Técnico Senior N2 (Carlos Ruiz)",
        "fecha_actualizacion": "02/12/2026",
        "criticidad": "Alta",
        "audiencia": "Uso Interno TI",
        "estado": "Publicado",
        "contenido": """Propósito: Garantizar la revocación inmediata de credenciales y el resguardo de información corporativa tras la desvinculación de un empleado.
Procedimiento Paso a Paso:
1. Bloqueo inmediato (plazo máximo 30 minutos tras notificación de RH): Deshabilitar la cuenta en Active Directory (Disable Account) y mover el objeto a la carpeta OU-Usuarios-Baja.
2. Cierre de sesiones activas: En el portal de administración de Microsoft 365, ejecutar la opción Revocar sesiones de inicio de sesión y restablecer la contraseña a una cadena aleatoria de 24 caracteres.
3. Respaldo de buzón y archivos: Convertir el buzón de correo a tipo Buzón Compartido para evitar consumo de licencia y transferir la propiedad de su carpeta OneDrive al jefe directo durante 30 días.
4. Recepción de hardware: Verificar físicamente el estado de la laptop, cargador y accesorios entregados, firmando la responsiva de devolución."""
    },
    {
        "id": "KB-004",
        "titulo": "Solución a Error de Conexión VPN (Error 809 y Certificado Expirado)",
        "categoria": "2. Redes y Conectividad",
        "subcategoria": "2.1 Acceso Remoto (VPN)",
        "etiquetas": ["#vpn", "#error-809", "#certificados"],
        "autor": "Técnico Soporte N1 (Jorge Díaz)",
        "aprobador": "Técnico Senior N2 (Carlos Ruiz)",
        "fecha_actualizacion": "03/12/2026",
        "criticidad": "Alta",
        "audiencia": "Uso Interno TI",
        "estado": "Publicado",
        "contenido": """Síntoma: El usuario remoto intenta conectarse al cliente VPN corporativo y recibe el mensaje "Error 809: No se pudo establecer la conexión de red entre su equipo y el servidor VPN", o bien una alerta de certificado digital inválido.
Causa Raíz: Bloqueo del puerto UDP 500/4500 por parte del router doméstico del usuario o caducidad del certificado raíz local almacenado en el equipo cliente.
Procedimiento de Solución:
1. Verificar conectividad base: Confirmar que el usuario tiene acceso estable a internet y que no está conectado desde una red pública con puertos restringidos (hoteles o aeropuertos).
2. Renovar certificado local: Abrir el símbolo del sistema (CMD) como administrador en el equipo del usuario y ejecutar el comando gpupdate /force para descargar el nuevo certificado desde el controlador de dominio.
3. Reiniciar servicios de red: Ejecutar en secuencia:
  - net stop PolicyAgent
  - net start PolicyAgent
  - ipconfig /flushdns
4. Validación: Pedir al usuario que cierre completamente el cliente VPN desde la bandeja del sistema, lo abra nuevamente e inicie sesión."""
    },
    {
        "id": "KB-005",
        "titulo": "Diagnóstico de Lentitud en Red Wi-Fi Corporativa y Limpieza de Caché DNS",
        "categoria": "2. Redes y Conectividad",
        "subcategoria": "2.2 Red Local e Inalámbrica (LAN / Wi-Fi)",
        "etiquetas": ["#wifi", "#dns"],
        "autor": "Técnico Soporte N1 (Luis Pérez)",
        "aprobador": "Técnico Senior N2 (Carlos Ruiz)",
        "fecha_actualizacion": "03/12/2026",
        "criticidad": "Media",
        "audiencia": "Autoservicio",
        "estado": "Publicado",
        "contenido": """Síntoma: Navegación extremadamente lenta en páginas internas o desconexiones intermitentes al moverse entre pisos de la oficina, aun cuando el icono de Wi-Fi muestra señal completa.
Causa Raíz: El adaptador inalámbrico permanece anclado a un punto de acceso (Access Point) lejano o mantiene registros DNS corruptos en la memoria caché local.
Procedimiento de Solución:
1. Reconexión de interfaz: Desactivar el Wi-Fi del equipo durante 10 segundos y volver a conectarse a la red CORP-5GHz.
2. Renovación de dirección IP y DNS: Abrir la terminal de Windows (CMD) y ejecutar los siguientes tres comandos uno por uno:
  - ipconfig /release
  - ipconfig /renew
  - ipconfig /flushdns
3. Verificación de latencia: Ejecutar ping 10.10.1.1 -n 10 (puerta de enlace interna). Si la pérdida de paquetes es del 0% y el tiempo es menor a 15 ms, la conexión queda restablecida."""
    },
    {
        "id": "KB-006",
        "titulo": "Restablecimiento de Autenticación Multifactor (2FA) por Cambio de Teléfono",
        "categoria": "1. Gestión de Identidad y Accesos (IAM)",
        "subcategoria": "1.2 Autenticación y Permisos",
        "etiquetas": ["#2fa", "#correo", "#active-directory"],
        "autor": "Técnico Soporte N1 (Ana López)",
        "aprobador": "Técnico Senior N2 (Carlos Ruiz)",
        "fecha_actualizacion": "04/12/2026",
        "criticidad": "Media",
        "audiencia": "Uso Interno TI",
        "estado": "Publicado",
        "contenido": """Síntoma: El usuario no puede iniciar sesión en su correo ni en la VPN porque cambió de teléfono móvil, perdió el anterior o desinstaló la aplicación Microsoft Authenticator.
Causa Raíz: El token criptográfico de segundo factor está vinculado únicamente al identificador de hardware del dispositivo móvil anterior.
Procedimiento de Solución:
1. Validación de identidad (obligatoria): Realizar una videollamada breve con el empleado solicitando su credencial física de la empresa para prevenir suplantación de identidad.
2. Reinicio de métodos 2FA: Ingresar al portal Microsoft Entra ID (Azure AD) > Usuarios, buscar al empleado, entrar a la pestaña Métodos de autenticación y seleccionar Exigir volver a registrar autenticación multifactor.
3. Vinculación del nuevo dispositivo: Indicar al usuario que inicie sesión en https://aka.ms/mfasetup desde su computadora, escanee el nuevo código QR con la app Microsoft Authenticator en su teléfono y confirme el código numérico de prueba."""
    },
    {
        "id": "KB-007",
        "titulo": "Solución a Error 503 y Bloqueo de Sesión en el Módulo de Facturación del ERP",
        "categoria": "3. Aplicaciones y Sistemas Internos",
        "subcategoria": "3.1 Sistema ERP y Facturación",
        "etiquetas": ["#erp", "#error-503", "#facturacion"],
        "autor": "Técnico Senior N2 (Carlos Ruiz)",
        "aprobador": "Técnico Senior N2 (Carlos Ruiz)",
        "fecha_actualizacion": "04/12/2026",
        "criticidad": "Alta",
        "audiencia": "Uso Interno TI",
        "estado": "Publicado",
        "contenido": """Síntoma: Al intentar timbrar una factura en el ERP, el sistema muestra "Error 503: Service Unavailable" o indica que el usuario ya tiene una sesión abierta bloqueando el folio.
Causa Raíz: Saturación del grupo de aplicaciones (Application Pool) en el servidor web IIS o cierre inesperado del navegador que dejó un registro huérfano en la tabla de sesiones activas.
Procedimiento de Solución:
1. Liberar sesión huérfana: Conectarse mediante escritorio remoto al servidor APP-ERP02, abrir la consola administrativa del ERP, ir a Monitoreo > Sesiones Activas, filtrar por el ID del usuario afectado y hacer clic en Forzar Cierre.
2. Reciclar servicio web (solo si el Error 503 afecta a múltiples usuarios): Abrir el Administrador de IIS en APP-ERP02, seleccionar Grupos de aplicaciones, dar clic derecho sobre ERP_Facturacion_Pool y seleccionar Reciclar (no usar Detener para no cortar transacciones en curso).
3. Limpieza en cliente: Indicar al usuario que presione Ctrl + Shift + R en su navegador para recargar el portal sin caché y vuelva a generar el timbrado."""
    },
    {
        "id": "SOP-008",
        "titulo": "Instalación y Activación de Licencias de Suite Ofimática",
        "categoria": "3. Aplicaciones y Sistemas Internos",
        "subcategoria": "3.2 Software Ofimático y Licencias",
        "etiquetas": ["#office", "#licencias"],
        "autor": "Técnico Soporte N1 (Jorge Díaz)",
        "aprobador": "Técnico Senior N2 (Carlos Ruiz)",
        "fecha_actualizacion": "04/12/2026",
        "criticidad": "Baja",
        "audiencia": "Autoservicio",
        "estado": "Publicado",
        "contenido": """Propósito: Permitir que cualquier colaborador instale y active correctamente Word, Excel, PowerPoint y Teams en su equipo asignado sin requerir intervención directa de un técnico.
Procedimiento Paso a Paso:
1. Acceso al portal: Abrir el navegador web e ingresar a https://portal.office.com utilizando el correo corporativo y contraseña habitual.
2. Descarga del instalador: En la esquina superior derecha, hacer clic en el botón Instalar aplicaciones y seleccionar Aplicaciones de Microsoft 365.
3. Ejecución: Abrir el archivo descargado (OfficeSetup.exe), aceptar los permisos de instalación y esperar entre 10 y 15 minutos con conexión estable a internet.
4. Activación: Al finalizar, abrir Excel, hacer clic en Iniciar sesión en la barra superior e ingresar nuevamente las credenciales corporativas para validar la licencia automáticamente."""
    },
    {
        "id": "KB-009",
        "titulo": "Configuración de Impresoras Multifuncionales en Red por IP Estática",
        "categoria": "4. Infraestructura Física y Gobernanza",
        "subcategoria": "4.1 Hardware y Periféricos",
        "etiquetas": ["#impresoras", "#ip-estatica"],
        "autor": "Técnico Soporte N1 (Luis Pérez)",
        "aprobador": "Técnico Senior N2 (Carlos Ruiz)",
        "fecha_actualizacion": "05/12/2026",
        "criticidad": "Baja",
        "audiencia": "Autoservicio",
        "estado": "Publicado",
        "contenido": """Síntoma: La impresora departamental aparece con estado "Sin conexión" en Windows o no aparece en la búsqueda automática de dispositivos.
Causa Raíz: El protocolo automático WSD de Windows perdió la ruta hacia el equipo multifuncional; la conexión debe realizarse mediante puerto TCP/IP estándar directo.
Procedimiento de Solución:
1. Identificar IP de la impresora: Revisar la etiqueta frontal pegada en el equipo físico según el piso:
  - Piso 1 (Recepción y Ventas): 10.10.20.51
  - Piso 2 (Finanzas y RH): 10.10.20.52
  - Piso 3 (Operaciones y TI): 10.10.20.53
2. Agregar dispositivo manualmente: En Windows, ir a Configuración > Bluetooth y dispositivos > Impresoras y escáneres y hacer clic en Agregar dispositivo.
3. Configurar puerto TCP/IP: Esperar 5 segundos y seleccionar La impresora que quiero no está en la lista -> Agregar una impresora por medio de una dirección IP o un nombre de host.
4. Finalizar: Elegir tipo de dispositivo Dispositivo TCP/IP, escribir la dirección IP correspondiente al piso, hacer clic en Siguiente e imprimir una página de prueba."""
    },
    {
        "id": "POL-010",
        "titulo": "Política de Clasificación, Tiempos de Respuesta (SLA) y Escalamiento de Tickets",
        "categoria": "4. Infraestructura Física y Gobernanza",
        "subcategoria": "4.2 Políticas y Acuerdos de Servicio (SLA)",
        "etiquetas": ["#sla", "#escalamiento"],
        "autor": "Técnico Senior N2 (Carlos Ruiz)",
        "aprobador": "Líder de TI (Roberto Méndez)",
        "fecha_actualizacion": "05/12/2026",
        "criticidad": "Media",
        "audiencia": "Uso Interno TI",
        "estado": "Publicado",
        "contenido": """Propósito: Establecer los tiempos máximos de atención (SLA) según la severidad del incidente y las reglas obligatorias antes de escalar un ticket al Nivel 2.
1. Matriz de Prioridades y Tiempos de Servicio:
  - Prioridad Crítica (P1): Caída total del ERP, servidor de correo o red de un piso completo. Tiempo de primera respuesta: 15 minutos. Tiempo máximo de resolución: 2 horas.
  - Prioridad Alta (P2): Usuario bloqueado sin poder operar (falla de VPN, alta de nuevo ingreso del día). Tiempo de primera respuesta: 30 minutos. Tiempo máximo de resolución: 4 horas.
  - Prioridad Media (P3): Degradación parcial del servicio con alternativa disponible (lentitud Wi-Fi, cambio de teléfono 2FA). Tiempo de primera respuesta: 2 horas. Tiempo máximo de resolución: 24 horas.
  - Prioridad Baja (P4): Solicitudes rutinarias o consultas (instalación de Office, configuración de impresora). Tiempo de primera respuesta: 4 horas. Tiempo máximo de resolución: 48 horas.
2. Reglas de Escalamiento de Nivel 1 a Nivel 2:
  - Ningún técnico Junior puede escalar un ticket sin haber buscado previamente en el KMS y documentado en el historial del ticket qué artículos intentó aplicar.
  - Si un incidente P1 o P2 supera el 50% de su tiempo SLA sin resolverse, el ticket debe escalarse automáticamente al Técnico Senior N2 con una bitácora clara de las pruebas realizadas."""
    }
]

# ==========================================
# GESTIÓN DE PERSISTENCIA (JSON)
# ==========================================
def load_articles():
    if not os.path.exists(DB_FILE):
        with open(DB_FILE, "w", encoding="utf-8") as f:
            json.dump(INITIAL_ARTICLES, f, ensure_ascii=False, indent=4)
        return INITIAL_ARTICLES
    with open(DB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_articles(articles):
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=4)

# ==========================================
# MOTOR DE BÚSQUEDA SEMÁNTICA / RAG LOCAL
# ==========================================
def semantic_rag_search(query, visible_articles, top_k=3):
    if not query.strip() or not visible_articles:
        return []
    
    # Construimos el corpus vectorial combinando título, tags, categoría y contenido
    corpus = [
        f"{art['id']} {art['titulo']} {' '.join(art['etiquetas'])} {art['categoria']} {art['contenido']}"
        for art in visible_articles
    ]
    
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(corpus + [query])
    
    query_vec = tfidf_matrix[-1]
    docs_vec = tfidf_matrix[:-1]
    
    similarities = cosine_similarity(query_vec, docs_vec).flatten()
    ranked_indices = similarities.argsort()[::-1]
    
    results = []
    for idx in ranked_indices[:top_k]:
        score = float(similarities[idx])
        if score > 0.03:  # Umbral mínimo de relevancia
            results.append((visible_articles[idx], score))
    return results

# ==========================================
# INTERFAZ PRINCIPAL Y CONTROL DE ROLES
# ==========================================
articles = load_articles()

# Barra lateral: Control de Acceso basado en Roles (RBAC)
st.sidebar.title("🛡️ KMS Soporte TI")
st.sidebar.markdown("**Control de Acceso (RBAC)**")

role = st.sidebar.selectbox(
    "Selecciona tu Rol Activo:",
    [
        "Técnico Soporte N1 (Junior)",
        "Técnico Soporte N2 (Senior)",
        "Administrador KMS (Líder TI)",
        "Usuario Final (Empleados)"
    ]
)

# Permisos según matriz definida
PERMISSIONS = {
    "Usuario Final (Empleados)": {"ver_interno": False, "crear": False, "aprobar": False, "admin": False},
    "Técnico Soporte N1 (Junior)": {"ver_interno": True, "crear": True, "aprobar": False, "admin": False},
    "Técnico Soporte N2 (Senior)": {"ver_interno": True, "crear": True, "aprobar": True, "admin": False},
    "Administrador KMS (Líder TI)": {"ver_interno": True, "crear": True, "aprobar": True, "admin": True},
}
current_perms = PERMISSIONS[role]

st.sidebar.info(
    f"**Permisos activos:**\n"
    f"- Lectura interna TI: {'✅' if current_perms['ver_interno'] else '❌ (Solo Autoservicio)'}\n"
    f"- Crear borradores: {'✅' if current_perms['crear'] else '❌'}\n"
    f"- Aprobar publicación: {'✅' if current_perms['aprobar'] else '❌'}\n"
    f"- Eliminar activos: {'✅' if current_perms['admin'] else '❌ (Solo en borrador N2)'}"
)

st.sidebar.divider()
st.sidebar.markdown("**Filtros de Taxonomía**")

categorias = ["Todas"] + sorted(list(set(a["categoria"] for a in articles)))
selected_cat = st.sidebar.selectbox("Categoría Principal:", categorias)

criticidades = ["Todas", "Alta", "Media", "Baja"]
selected_crit = st.sidebar.selectbox("Nivel de Criticidad:", criticidades)

# Filtrado de visibilidad según rol y estado
visible_articles = []
for art in articles:
    # Usuario final solo ve publicados de Autoservicio
    if not current_perms["ver_interno"]:
        if art["audiencia"] != "Autoservicio" or art["estado"] != "Publicado":
            continue
    # Técnicos N1 ven publicados y sus borradores; N2/Admin ven todo
    visible_articles.append(art)

# ==========================================
# ENCABEZADO Y MÉTRICAS RÁPIDAS
# ==========================================
st.title("Base de Conocimiento Centralizada — Mesa de Ayuda TI")
st.caption("Sistema de Gestión del Conocimiento con Buscador Semántico (RAG) y Gobernanza por Roles")

col1, col2, col3, col4 = st.columns(4)
publicados = [a for a in visible_articles if a["estado"] == "Publicado"]
borradores = [a for a in visible_articles if a["estado"] != "Publicado"]
alta_crit = [a for a in publicados if a["criticidad"] == "Alta"]

col1.metric("Activos Disponibles", len(publicados))
col2.metric("Criticidad Alta", len(alta_crit))
col3.metric("Pendientes de Aprobación", len(borradores))
col4.metric("Perfil Activo", role.split("(")[0].strip())

# ==========================================
# PESTAÑAS FUNCIONALES
# ==========================================
tabs_list = ["🤖 Asistente RAG (Consulta Operativa)", "📚 Catálogo Taxonómico"]
if current_perms["crear"]:
    tabs_list.append("✍️ Crear Nuevo Activo")
if current_perms["aprobar"]:
    tabs_list.append(f"✅ Flujo de Aprobación ({len(borradores)})")

tabs = st.tabs(tabs_list)

# ------------------------------------------
# TAB 1: ASISTENTE RAG CON CITACIÓN DE FUENTES
# ------------------------------------------
with tabs[0]:
    st.subheader("Consulta Operativa Asistida (RAG)")
    st.write("Describe el incidente, código de error o requerimiento. El motor recuperará los activos autorizados según tu rol y citará las fuentes internas.")
    
    query = st.text_input(
        "¿Qué problema técnico necesitas resolver hoy?",
        placeholder="Ej. Error 809 al conectar VPN, Error 503 en facturación ERP, configurar impresora piso 2..."
    )
    
    if query:
        # Solo busca sobre artículos ya Publicados y permitidos para el rol
        searchable_docs = [a for a in visible_articles if a["estado"] == "Publicado"]
        matches = semantic_rag_search(query, searchable_docs, top_k=3)
        
        if not matches:
            st.warning("No se encontraron activos publicados que coincidan con tu consulta o tu nivel de permisos no tiene acceso a ellos.")
        else:
            top_doc, top_score = matches[0]
            st.success(f"**Respuesta Recomendada basada en fuente interna `{top_doc['id']}`** (Relevancia semántica: {top_score*100:.1f}%)")
            
            with st.container(border=True):
                st.markdown(f"### [{top_doc['id']}] {top_doc['titulo']}")
                st.markdown(
                    f"**Categoría:** `{top_doc['categoria']} > {top_doc['subcategoria']}` | "
                    f"**Criticidad:** `{top_doc['criticidad']}` | **Actualizado:** `{top_doc['fecha_actualizacion']}`"
                )
                st.markdown(top_doc["contenido"])
                st.caption(f"📌 Fuente verificada por: {top_doc['aprobador']} | Etiquetas: {' '.join(top_doc['etiquetas'])}")
            
            if len(matches) > 1:
                st.markdown("#### Otras fuentes relacionadas citadas:")
                for doc, score in matches[1:]:
                    with st.expander(f"📄 [{doc['id']}] {doc['titulo']} — Coincidencia: {score*100:.1f}%"):
                        st.markdown(f"**Metadatos:** Autor: {doc['autor']} | Aprobador: {doc['aprobador']} | Criticidad: {doc['criticidad']}")
                        st.text(doc["contenido"])

# ------------------------------------------
# TAB 2: CATÁLOGO TAXONÓMICO Y METADATOS
# ------------------------------------------
with tabs[1]:
    st.subheader("Explorador de Base Documental")
    
    filtered = visible_articles
    if selected_cat != "Todas":
        filtered = [a for a in filtered if a["categoria"] == selected_cat]
    if selected_crit != "Todas":
        filtered = [a for a in filtered if a["criticidad"] == selected_crit]
        
    if not filtered:
        st.info("No hay artículos que coincidan con los filtros seleccionados.")
    else:
        # Tabla resumen de metadatos
        df_meta = pd.DataFrame([
            {
                "ID": a["id"],
                "Título": a["titulo"],
                "Categoría": a["categoria"],
                "Criticidad": a["criticidad"],
                "Audiencia": a["audiencia"],
                "Estado": a["estado"],
                "Actualización": a["fecha_actualizacion"]
            }
            for a in filtered
        ])
        st.dataframe(df_meta, use_container_width=True, hide_index=True)
        
        st.markdown("### Detalle de Activos")
        for idx_f, art in enumerate(filtered):
            badge = "🟢 Publicado" if art["estado"] == "Publicado" else "🟡 Borrador (Pendiente)"
            with st.expander(f"**{art['id']}** — {art['titulo']}  |  [{badge}]  |  Criticidad: {art['criticidad']}"):
                c1, c2, c3 = st.columns(3)
                c1.markdown(f"**Categoría:** {art['categoria']}\n\n**Subcategoría:** {art['subcategoria']}")
                c2.markdown(f"**Autor:** {art['autor']}\n\n**Aprobador:** {art['aprobador']}")
                c3.markdown(f"**Última Revisión:** {art['fecha_actualizacion']}\n\n**Audiencia:** {art['audiencia']}")
                st.markdown(f"**Etiquetas:** `{' '.join(art['etiquetas'])}`")
                st.divider()
                st.markdown(art["contenido"])
                
                # Botón de eliminación directa solo para el Administrador KMS
                if current_perms["admin"]:
                    st.divider()
                    if st.button(f"🗑️ Eliminar Activo {art['id']}", key=f"admin_del_{art['id']}_{idx_f}"):
                        articles = [a for a in articles if a["id"] != art["id"]]
                        save_articles(articles)
                        st.warning(f"Activo `{art['id']}` eliminado permanentemente.")
                        st.rerun()

# ------------------------------------------
# TAB 3: CREACIÓN DE NUEVOS ACTIVOS (EXTERIORIZACIÓN SECI)
# ------------------------------------------
if current_perms["crear"]:
    tab_create_idx = tabs_list.index("✍️ Crear Nuevo Activo")
    with tabs[tab_create_idx]:
        st.subheader("Registrar Nuevo Activo de Conocimiento (Fase Exteriorización SECI)")
        st.write("Los artículos creados por Nivel 1 pasan a estado **Borrador** hasta ser validados por un Técnico Senior N2.")
        
        with st.form("form_nuevo_activo"):
            col_a, col_b = st.columns(2)
            new_id = col_a.text_input("ID del Activo:", value=f"KB-0{len(articles)+1}")
            new_titulo = col_b.text_input("Título estandarizado:", placeholder="Ej. Solución a error de sincronización en OneDrive")
            
            new_cat = col_a.selectbox("Categoría Principal:", [
                "1. Gestión de Identidad y Accesos (IAM)",
                "2. Redes y Conectividad",
                "3. Aplicaciones y Sistemas Internos",
                "4. Infraestructura Física y Gobernanza"
            ])
            new_subcat = col_b.text_input("Subcategoría:", placeholder="Ej. 3.2 Software Ofimático y Licencias")
            
            new_crit = col_a.selectbox("Nivel de Criticidad:", ["Alta", "Media", "Baja"])
            new_aud = col_b.selectbox("Audiencia (Permisos):", ["Uso Interno TI", "Autoservicio"])
            
            new_tags = st.text_input("Etiquetas separadas por coma:", placeholder="#onedrive, #sincronizacion, #office")
            new_content = st.text_area(
                "Contenido Estandarizado (Síntoma / Causa Raíz / Procedimiento Paso a Paso):",
                height=200
            )
            
            submitted = st.form_submit_button("Guardar Activo en el KMS")
            if submitted:
                if not new_titulo.strip() or not new_content.strip():
                    st.error("El título y el contenido son obligatorios.")
                else:
                    estado_inicial = "Publicado" if current_perms["aprobar"] else "Borrador"
                    aprobador_inicial = role if current_perms["aprobar"] else "Pendiente de validación N2"
                    tags_list = [t.strip() if t.strip().startswith("#") else f"#{t.strip()}" for t in new_tags.split(",") if t.strip()]
                    
                    nuevo_doc = {
                        "id": new_id.strip(),
                        "titulo": new_titulo.strip(),
                        "categoria": new_cat,
                        "subcategoria": new_subcat.strip() or "General",
                        "etiquetas": tags_list or ["#general"],
                        "autor": role,
                        "aprobador": aprobador_inicial,
                        "fecha_actualizacion": datetime.now().strftime("%d/%m/%Y"),
                        "criticidad": new_crit,
                        "audiencia": new_aud,
                        "estado": estado_inicial,
                        "contenido": new_content.strip()
                    }
                    articles.append(nuevo_doc)
                    save_articles(articles)
                    st.success(f"Activo `{new_id}` guardado correctamente con estado: **{estado_inicial}**.")
                    st.rerun()

# ------------------------------------------
# TAB 4: FLUJO DE APROBACIÓN (GOBERNANZA N2 / ADMIN)
# ------------------------------------------
if current_perms["aprobar"]:
    tab_approve_idx = tabs_list.index(f"✅ Flujo de Aprobación ({len(borradores)})")
    with tabs[tab_approve_idx]:
        st.subheader("Validación y Publicación de Borradores")
        pendientes = [a for a in articles if a["estado"] != "Publicado"]
        
        if not pendientes:
            st.success("No hay artículos pendientes de aprobación en este momento.")
        else:
            for idx, art in enumerate(articles):
                if art["estado"] != "Publicado":
                    with st.container(border=True):
                        st.markdown(f"### [{art['id']}] {art['titulo']}")
                        st.markdown(f"**Autor:** {art['autor']} | **Categoría:** {art['categoria']} | **Criticidad:** {art['criticidad']}")
                        st.text(art["contenido"])
                        
                        c_btn1, c_btn2, c_btn3 = st.columns([1.3, 1.3, 2.4])
                        if c_btn1.button("✅ Aprobar y Publicar", key=f"approve_{art['id']}_{idx}", use_container_width=True):
                            articles[idx]["estado"] = "Publicado"
                            articles[idx]["aprobador"] = role
                            articles[idx]["fecha_actualizacion"] = datetime.now().strftime("%d/%m/%Y")
                            save_articles(articles)
                            st.success(f"Artículo `{art['id']}` aprobado y disponible en el buscador RAG.")
                            st.rerun()
                            
                        if c_btn2.button("🗑️ Rechazar y Eliminar", key=f"delete_{art['id']}_{idx}", use_container_width=True):
                            articles.pop(idx)
                            save_articles(articles)
                            st.warning(f"Borrador `{art['id']}` rechazado y eliminado del sistema.")
                            st.rerun()