using Images
using FileIO
using Statistics

function loadFolderImages(folderPath::String)
    imagePaths = String[]
    imageLabels = String[]

    for (root, dirs, files) in walkdir(folderPath)
        for file in files
            if endswith(lowercase(file), ".jpg")
                push!(imagePaths, joinpath(root, file))
                push!(imageLabels, basename(root))
            end
        end
    end

    @assert(!isempty(imagePaths), "No se encontraron imágenes en: $folderPath")
    println("Imágenes cargadas: ", length(imagePaths))

    features = [extractImageFeatures(FileIO.load(path)) for path in imagePaths]
    inputs = reduce(vcat, [f' for f in features])

    return (inputs, imageLabels)
end

function extractImageFeatures(img)::Vector{Float64}
    grayImg = Float64.(Gray.(img))
    rows, cols = size(grayImg)

    mascara = grayImg .< 0.5
    filasConLogo = vec(any(mascara, dims=2))
    colsConLogo  = vec(any(mascara, dims=1))

    filaInicio = something(findfirst(filasConLogo), 1)
    filaFin    = something(findlast(filasConLogo),  rows)
    colInicio  = something(findfirst(colsConLogo),  1)
    colFin     = something(findlast(colsConLogo),   cols)

    logoAlto = filaFin - filaInicio

    # Dividir el bounding box en 3 franjas horizontales
    franja1 = grayImg[filaInicio : filaInicio + round(Int, logoAlto * 0.33), colInicio:colFin]
    franja2 = grayImg[filaInicio + round(Int, logoAlto * 0.33) : filaInicio + round(Int, logoAlto * 0.66), colInicio:colFin]
    franja3 = grayImg[filaInicio + round(Int, logoAlto * 0.66) : filaFin, colInicio:colFin]

    # Cada franja aporta media y std → 6 características en total
    return [
        mean(franja1), std(franja1),
        mean(franja2), std(franja2),
        mean(franja3), std(franja3)
    ]
end