import json
import plotly.graph_objects as go
import os

colors = [
    "red",
    "blue",
    "green",
    "orange",
    "purple",
    "brown",
    "pink",
    "cyan"
]

def cargar_json(ruta_json):
    with open(ruta_json, "r") as f:
        try:
            data = json.load(f)
        except:
            f.seek(0)
            data = [json.loads(line) for line in f]
    return data

def guardar_best_values(rutas_json, output_html="best_values.html"):
    
    fig = go.Figure()
    
    global_x = 1
    
    for idx, ruta_json in enumerate(rutas_json):
        
        if not os.path.exists(ruta_json):
            print(f"No existe: {ruta_json}")
            continue
        
        print(f"cargando {ruta_json}")
        
        data = cargar_json(ruta_json)
        
        y = []
        x = []
        customdata = []
        
        for item in data:
            
            if "best_val_acc_model" in item and "prompt" in item:
                
                x.append(global_x)
                y.append(item["best_val_acc_model"])
                customdata.append(item)
                
                global_x += 1
                
        nombre_json = os.path.basename(ruta_json)
        
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode='lines+markers',
                name=f"results {idx+1}",
                line=dict(
                    color=colors[idx % len(colors)],
                    width=2
                ),
                marker=dict(
                    size=8
                ),
                customdata=customdata,
            )
        )
    
    """if not os.path.exists(ruta_json):
        print(f"Error: no se encontró {ruta_json}")
        return

    print(f"Cargando datos desde {ruta_json}...")

    # Soporta JSON o JSONL
    with open(ruta_json, "r") as f:
        try:
            data = json.load(f)
        except:
            f.seek(0)
            data = [json.loads(line) for line in f]

    # --- Extraer valores ---
    y = []
    x = []
    customdata = []

    for item in data:
        if "best_val_acc_model" in item and "prompt" in item:
            y.append(item["best_val_acc_model"])
            x.append(len(x) + 1)
            customdata.append(item)  # 👈 guardamos el prompt

    x = list(range(1, len(y) + 1))

    # --- Crear figura ---
    fig = go.Figure(
        data=go.Scatter(
            x=x,
            y=y,
            mode='lines+markers',
            customdata=customdata,
            #hovertemplate="Run: %{x}<br>Acc: %{y}<br>Prompt: %{customdata}<extra></extra>"
        )
    )"""

    fig.update_layout(
        title="Best Model Accuracy per Run",
        xaxis_title="Run",
        yaxis_title="Best Model Accuracy"
    )

    fig.write_html(
        output_html,
        include_plotlyjs=True,
        full_html=True,
        post_script="""
        document.addEventListener("DOMContentLoaded", function(){

            // Crear modal oculto
            var modal = document.createElement("div");
            modal.style.position = "fixed";
            modal.style.top = "50%";
            modal.style.left = "50%";
            modal.style.transform = "translate(-50%, -50%)";
            modal.style.width = "60%";
            modal.style.maxHeight = "70%";
            modal.style.overflowY = "auto";
            modal.style.background = "white";
            modal.style.border = "2px solid black";
            modal.style.padding = "15px";
            modal.style.zIndex = "1000";
            modal.style.display = "none";
            modal.style.whiteSpace = "pre-wrap";
            modal.style.fontSize = "13px";

            // Botón cerrar
            var closeBtn = document.createElement("button");
            closeBtn.innerHTML = "Cerrar";
            closeBtn.style.marginBottom = "10px";
            closeBtn.onclick = function(){
                modal.style.display = "none";
            };

            modal.appendChild(closeBtn);

            // Contenido
            var content = document.createElement("div");
            modal.appendChild(content);

            document.body.appendChild(modal);

            var plot = document.querySelector('.plotly-graph-div');

            if(plot){
                plot.on('plotly_click', function(data){
                    var point = data.points[0];
                    var info = point.customdata;

                    content.innerHTML =
                        "<b>Run:</b> " + point.x + "<br>" +
                        "<b>Accuracy:</b> " + point.y + "<br><br>" +
                        "<b>Prompt:</b><br>" + info.prompt;

                    modal.style.display = "block";
                });
            }

            // Cerrar al hacer click fuera
            window.onclick = function(event){
                if(event.target === modal){
                    modal.style.display = "none";
                }
            };
        });
        """
    )

    print(f"HTML guardado en: {output_html}")


if __name__ == "__main__":
    
    rutas = ["/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/results_recopilation_sonar_spsa_280426_12.json","/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/results_recopilation_sonar_spsa_050526_15.json","/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/results_recopilation_sonar_spsa_120526_pca.json","/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/results_recopilation_sonar_spsa_150526_pca.json","/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/results_recopilation_sonar_spsa_180526_pca.json","/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/results_recopilation_sonar_spsa_200526_pca.json"]
    
    guardar_best_values(rutas, "figure_interactive.html")
