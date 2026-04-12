include("firmas.jl")
include("procesamientoImagenes.jl")

# 1. Cargar imágenes y extraer características
(inputs, targets) = loadFolderImages("DatasetLogos/train")

# Llamamos a la función definida en firmas.jl
normalizeMinMax!(inputs) 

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