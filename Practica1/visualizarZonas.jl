using Images
using FileIO

img = FileIO.load("DatasetLogos/train/adidas_real/adidas_real_1.jpg")
grayImg = Float64.(Gray.(img))
rows, cols = size(grayImg)

mascara = grayImg .< 0.5
filasConLogo = vec(any(mascara, dims=2))
colsConLogo  = vec(any(mascara, dims=1))

filaInicio = findfirst(filasConLogo)
filaFin    = findlast(filasConLogo)
colInicio  = findfirst(colsConLogo)
colFin     = findlast(colsConLogo)

logoAlto  = filaFin - filaInicio
logoAncho = colFin  - colInicio

# Marcar zonas
grayImg[filaInicio : filaInicio + round(Int, logoAlto * 0.5),  colInicio:colFin] .= 1.0
grayImg[filaInicio + round(Int, logoAlto * 0.6) : filaFin,     colInicio:colFin] .= 0.0

save("preview_zonas.png", Gray.(grayImg))