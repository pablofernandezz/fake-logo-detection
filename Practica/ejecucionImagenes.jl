include("firmas.jl")
include("procesamientoImagenes.jl")
using Random

Random.seed!(123)


# ====================================================================
# 1. Cargar imágenes y normalizar
# ====================================================================
(inputs, targets) = loadFolderImages("../DatasetLogos/train_filtrado")

# Normalizamos los datos extraídos
normalizeMinMax!(inputs) 

println("Imágenes cargadas: ", length(targets))
println("Tamaño inputs: ", size(inputs))   
println("Clases encontradas: ", unique(targets)) 

# ====================================================================
# 2. Crear índices de validación cruzada
# ====================================================================
k = 10
targets_bool = targets .== "adidas_fake"
crossValIdx = crossvalidation(targets_bool, k)

# ====================================================================
# 3. BLOQUE DE MODELOS (Descomentar el que se quiera usar)
# ====================================================================

#= 3.1 Probar con un modelo (Red Neuronal Artificial)
resultados = modelCrossValidation(
    :ANN,
    Dict(
        "topology" => [32, 16],         
        "learningRate" => 0.01,     
        "maxEpochs" => 1000,        
        "validationRatio" => 0.2,   
        "maxEpochsVal" => 20,       
        "numExecutions" => 5        
    ),
    (convert(Array{Float32,2}, inputs), targets),
    crossValIdx
)

(acc, errRate, recall, spec, prec, npv, f1, cm) = resultados
println("\n--- Resultados ANN ---")
println("Accuracy:    ", round(acc[1], digits=4), " ± ", round(acc[2], digits=4))
println("F1:          ", round(f1[1],  digits=4), " ± ", round(f1[2],  digits=4))
println("Recall:      ", round(recall[1], digits=4), " ± ", round(recall[2], digits=4))
println("Matriz de confusión:\n", cm)
=#


# 3.2 Probar con un modelo (Máquinas de Vectores Soporte - SVM)
resultados = modelCrossValidation(
    :SVC,
    Dict(
        "kernel" => "linear",  
        "C" => 0.1             
    ),
    (convert(Array{Float32,2}, inputs), targets),
    crossValIdx
)

(acc, errRate, recall, spec, prec, npv, f1, cm) = resultados
println("\n--- Resultados SVM ---")
println("Accuracy:    ", round(acc[1], digits=4), " ± ", round(acc[2], digits=4))
println("F1:          ", round(f1[1],  digits=4), " ± ", round(f1[2],  digits=4))
println("Recall:      ", round(recall[1], digits=4), " ± ", round(recall[2], digits=4))
println("Matriz de confusión:\n", cm)


#= 3.3 Árboles de decisión
resultados = modelCrossValidation(
    :DecisionTreeClassifier,
    Dict(
        "max_depth" => 2  
    ),
    (convert(Array{Float32,2}, inputs), targets),
    crossValIdx
)

(acc, errRate, recall, spec, prec, npv, f1, cm) = resultados
println("\n--- Resultados Árboles ---")
println("Accuracy:    ", round(acc[1], digits=4), " ± ", round(acc[2], digits=4))
println("F1:          ", round(f1[1],  digits=4), " ± ", round(f1[2],  digits=4))
println("Recall:      ", round(recall[1], digits=4), " ± ", round(recall[2], digits=4))
=#


#= 3.4 k-vecinos más cercanos
resultados = modelCrossValidation(
    :KNeighborsClassifier,
    Dict(
        "n_neighbors" => 1 
    ),
    (convert(Array{Float32,2}, inputs), targets),
    crossValIdx
)

(acc, errRate, recall, spec, prec, npv, f1, cm) = resultados
println("\n--- Resultados kNN ---")
println("Accuracy:    ", round(acc[1], digits=4), " ± ", round(acc[2], digits=4))
println("F1:          ", round(f1[1],  digits=4), " ± ", round(f1[2],  digits=4))
println("Recall:      ", round(recall[1], digits=4), " ± ", round(recall[2], digits=4))
=#


#= 3.5 DoMe
resultados = modelCrossValidation(
    :DoME,
    Dict(
        "maximumNodes" => 10 
    ),
    (convert(Array{Float32,2}, inputs), targets),
    crossValIdx
)

(acc, errRate, recall, spec, prec, npv, f1, cm) = resultados
println("\n--- Resultados DoME ---")
println("Accuracy:    ", round(acc[1], digits=4), " ± ", round(acc[2], digits=4))
println("F1:          ", round(f1[1],  digits=4), " ± ", round(f1[2],  digits=4))
println("Recall:      ", round(recall[1], digits=4), " ± ", round(recall[2], digits=4))
=#