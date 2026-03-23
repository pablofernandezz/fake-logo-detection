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

    # Zonas definidas como proporción del tamaño de la imagen
    # Zona "Rayas": 15%-55% de alto, 23%-77% de ancho
    r1_ini = round(Int, rows * 0.15);  r1_fin = round(Int, rows * 0.55)
    c1_ini = round(Int, cols * 0.23);  c1_fin = round(Int, cols * 0.77)

    # Zona "Nombre": 62%-85% de alto, 23%-77% de ancho
    r2_ini = round(Int, rows * 0.62);  r2_fin = round(Int, rows * 0.85)
    c2_ini = round(Int, cols * 0.23);  c2_fin = round(Int, cols * 0.77)

    zonaRayas  = grayImg[r1_ini:r1_fin, c1_ini:c1_fin]
    zonaNombre = grayImg[r2_ini:r2_fin, c2_ini:c2_fin]

    return [mean(zonaRayas), std(zonaRayas), mean(zonaNombre), std(zonaNombre)]
end