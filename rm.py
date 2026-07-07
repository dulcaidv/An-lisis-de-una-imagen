import cv2
import numpy as np

# 1. Cargar imagen
img= cv2.imread("c:/Users/dulce/Documents/P/PDI/RM.jpg")
print("Dimensiones:", img.shape)

# 2. Preprocesamiento
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # en escala de grises

# b. Ajustar brillo/contraste
gray_adj = cv2.convertScaleAbs(gray, alpha=1.2, beta=30)
# alpha=contraste, beta=brillo

# 3. Segmentación
# a. Umbralización
valor_umbral = 104  
_, img_bin = cv2.threshold(gray_adj, valor_umbral, 255, cv2.THRESH_BINARY_INV)

# b. Separar canales RGB
b, g, r = cv2.split(img)

# 4. Análisis de características
# a. Área del objeto segmentado
area = np.count_nonzero(img_bin)
print("Área en píxeles:", area)

# b. Bounding box
x, y, w, h = cv2.boundingRect(img_bin)

# c. Dibujar bounding box
cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

# Mostrar resultados
cv2.imshow("Original", img)
cv2.imshow("Gris con ajustes en brillo y contraste", gray_adj)
cv2.imshow("Binaria", img_bin)
cv2.waitKey(0)
cv2.destroyAllWindows()
