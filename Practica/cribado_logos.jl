using Images
using FileIO
using Statistics
using ImageBinarization
using ImageMorphology

# =============================================================================
# 1. FUNCIÓN DE ANÁLISIS (Basada en vuestro visualizarZonas.jl)
# Devuelve 'true' si detecta separación (Símbolo + Texto), 'false' si no.
# =============================================================================
function tiene_texto(ruta_img::String)
    img     = FileIO.load(ruta_img)
    grayImg = Gray.(img)
    rows, cols = size(grayImg)

    # Binarización automática
    umbral_otsu    = otsu_threshold(grayImg)
    mascara_oscura = grayImg .< umbral_otsu
    mascara_clara  = grayImg .> umbral_otsu

    function score_mascara(mascara)
        etiq  = label_components(closing(mascara, trues(3,3)))
        n_lbl = maximum(etiq)
        n_lbl < 2 && return 0.0
        areas = [sum(etiq .== lbl) for lbl in 2:n_lbl]
        return Float64(maximum(areas)^2) / length(areas)
    end

    if score_mascara(mascara_oscura) > score_mascara(mascara_clara)
        mascara_inicial = mascara_oscura
    else
        mascara_inicial = mascara_clara
    end

    # Limpieza
    mascara = closing(mascara_inicial, trues(3, 3))
    area_min_px    = round(Int, rows * cols * 0.0005)
    etiq_raw       = label_components(mascara)
    mascara_limpia = falses(rows, cols)
    for lbl in 1:maximum(etiq_raw)
        if sum(etiq_raw .== lbl) >= area_min_px
            mascara_limpia .|= (etiq_raw .== lbl)
        end
    end
    mascara = mascara_limpia

    # Bounding Box global
    filas_activas = findall(vec(any(mascara, dims=2)))
    cols_activas  = findall(vec(any(mascara, dims=1)))

    if isempty(filas_activas) || isempty(cols_activas)
        return false # Si la foto es puro ruido o vacía, la descartamos
    end

    r_global_min = first(filas_activas)
    r_global_max = last(filas_activas)
    c_global_min = first(cols_activas)
    c_global_max = last(cols_activas)

    # Perfil horizontal para buscar la separación
    region_logo = mascara[r_global_min:r_global_max, c_global_min:c_global_max]
    perfil      = Float64.(vec(sum(region_logo, dims=2)))
    n_filas     = length(perfil)

    ventana = max(3, round(Int, n_filas * 0.03))
    function suavizar(v, w)
        out = zeros(Float64, length(v))
        for i in eachindex(v)
            i0 = max(1, i - w); i1 = min(length(v), i + w)
            out[i] = mean(v[i0:i1])
        end
        return out
    end
    perfil_suave = suavizar(perfil, ventana)

    # Buscamos el corte
    zona_ini = max(1, round(Int, n_filas * 0.25))
    zona_fin = min(n_filas, round(Int, n_filas * 0.75))
    
    if zona_ini >= zona_fin
        return false
    end
    
    _, idx_min_local = findmin(perfil_suave[zona_ini:zona_fin])
    fila_corte_rel = zona_ini + idx_min_local - 1
    
    media_sup   = mean(perfil_suave[1:fila_corte_rel])
    media_inf   = mean(perfil_suave[fila_corte_rel:end])
    val_min     = perfil_suave[fila_corte_rel]
    umbral_sep  = 0.60

    # ¿Hay hueco notable entre el logo de arriba y las letras de abajo?
    hay_sep = val_min < (umbral_sep * min(media_sup, media_inf))
    
    return hay_sep
end

# =============================================================================
# 2. BUCLE DE CRIBADO
# =============================================================================
function cribar_dataset(ruta_origen::String, ruta_destino::String)
    println("--- INICIANDO CRIBADO ---")
    println("Origen:  $ruta_origen")
    println("Destino: $ruta_destino\n")

    if !isdir(ruta_destino)
        mkdir(ruta_destino)
    end
    
    fotos_ok = 0
    fotos_descartadas = 0

    for (root, dirs, files) in walkdir(ruta_origen)
        for file in files
            if endswith(lowercase(file), ".jpg") || endswith(lowercase(file), ".jpeg")
                ruta_img = joinpath(root, file)
                
                # Crear subcarpetas en destino manteniendo la estructura (ej: adidas_real, adidas_fake)
                clase = basename(root)
                carpeta_clase_destino = joinpath(ruta_destino, clase)
                if !isdir(carpeta_clase_destino)
                    mkdir(carpeta_clase_destino)
                end
                
                try
                    if tiene_texto(ruta_img)
                        # Si tiene texto, la copiamos al nuevo dataset
                        cp(ruta_img, joinpath(carpeta_clase_destino, file), force=true)
                        println("✅ Conservada: $clase / $file")
                        fotos_ok += 1
                    else
                        # Si no tiene, la ignoramos
                        println("❌ Descartada (Sin texto claro): $clase / $file")
                        fotos_descartadas += 1
                    end
                catch e
                    println("⚠️ Error procesando $file: $e")
                end
            end
        end
    end
    println("\n--- RESUMEN ---")
    println("Imágenes conservadas (Símbolo + Texto): $fotos_ok")
    println("Imágenes descartadas: $fotos_descartadas")
    println("Nuevo dataset guardado en: $ruta_destino")
end

# =============================================================================
# EJECUCIÓN
# =============================================================================
# Aquí indicamos de dónde lee y dónde guarda lo filtrado
ruta_entrada = "../DatasetLogos/train"
ruta_salida  = "../DatasetLogos/train_filtrado"

cribar_dataset(ruta_entrada, ruta_salida)