include("firmas.jl")
include("procesamientoImagenes.jl")

# 1. Cargar imágenes y extraer características
(inputs, targets) = loadFolderImages("DatasetLogos/train")

# Llamamos a la función definida en firmas.jl
normalizeMinMax!(inputs) 

# Comprobar que las dimensiones son correctas
println("Tamaño inputs: ", size(inputs))   # debería ser (N × 4)include("firmas.jl")
include("procesamientoImagenes.jl")

# 1. Cargar imágenes y extraer características
(inputs, targets) = loadFolderImages("DatasetLogos/train")

# Comprobar que las dimensiones son correctas
println("Tamaño inputs: ", size(inputs))   # debería ser (N × 4)
println("Tamaño targets: ", length(targets)) # debería ser N
println("Clases encontradas: ", unique(targets)) # ["adidas_fake", "adidas_real"]
#println("Primera fila de inputs: ", inputs[1, :]) # 4 valores: mediaRayas, stdRayas, mediaNombre, stdNombre

# 2. Crear índices de validación cruzada
k = 10
# Pasamos los textos a un vector de booleanos true/false para que Julia
# use la función crossvalidation(::AbstractArray{Bool,1})
targets_bool = targets .== "adidas_fake"
crossValIdx = crossvalidation(targets_bool, k)

#= 3.1 Probar con un modelo (Red Neuronal Artificial)
resultados = modelCrossValidation(
    :ANN,
    Dict(
        "topology" => [32, 16],         
        "learningRate" => 0.01,     # Tasa de aprendizaje según memoria
        "maxEpochs" => 1000,        # Épocas máximas según memoria
        "validationRatio" => 0.2,   # Reservamos un 20% para la validación
        "maxEpochsVal" => 20,       # Parada temprana según memoria
        "numExecutions" => 5        # Hacemos 5 ejecuciones por fold para calcular la media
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

#= 3.2 Probar con un modelo (Máquinas de Vectores Soporte - SVM)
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
=#

#=3.3 Árboles de decisión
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

#=
#3.4 k-vecinos más cercanos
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

#3.5 DoMe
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
println("Tamaño targets: ", length(targets)) # debería ser N
println("Clases encontradas: ", unique(targets)) # ["adidas_fake", "adidas_real"]
#println("Primera fila de inputs: ", inputs[1, :]) # 4 valores: mediaRayas, stdRayas, mediaNombre, stdNombre

# 2. Crear índices de validación cruzada
k = 10
# Pasamos los textos a un vector de booleanos true/false para que Julia
# use la función crossvalidation(::AbstractArray{Bool,1})
targets_bool = targets .== "adidas_fake"
crossValIdx = crossvalidation(targets_bool, k)

# 3. Probar con un modelo
resultados = modelCrossValidation(
    :SVC,
    Dict("C" => 1, "kernel" => "rbf", "gamma" => 3),
    (convert(Array{Float32,2}, inputs), targets),
    crossValIdx
)

(acc, errRate, recall, spec, prec, npv, f1, cm) = resultados

println("\n--- Resultados ---")
println("Accuracy:    ", round(acc[1], digits=4), " ± ", round(acc[2], digits=4))
println("F1:          ", round(f1[1],  digits=4), " ± ", round(f1[2],  digits=4))
println("Matriz de confusión:\n", cm)
