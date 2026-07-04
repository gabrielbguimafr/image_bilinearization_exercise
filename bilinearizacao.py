import cv2
import numpy as np

'''img = cv2.imread('cbf.png')
img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
suave = cv2.GaussianBlur(img, (7,7), 0)
(T, bin) = cv2.threshold(suave, 160, 255, cv2.THRESH_BINARY)
(T, binI) = cv2.threshold(suave, 160, 255, cv2.THRESH_BINARY_INV)
resultado = np.vstack([np.hstack([suave, bin]), np.hstack([binI, cv2.bitwise_and(img, img, mask = binI)])])
cv2.imshow("Binarização da imagem", resultado)
cv2.waitKey(0)'''

def bgr_to_gray(img):
    """
    Converte uma imagem BGR para escala de cinza.
    
    Parâmetros:
    img (numpy.ndarray): Imagem BGR.
    
    Retorna:
    numpy.ndarray: Imagem em escala de cinza.
    """

    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]
    cinza = 0.299 * r + 0.587 * g + 0.114 * b
    return cinza.astype(np.uint8)

def kernel_gaussiano(tamanho, sigma):
    """
    Gera um kernel gaussiano 2D.
    
    Parâmetros:
    tamanho (int): Tamanho do kernel (deve ser ímpar).
    sigma (float): Desvio padrão da distribuição gaussiana.
    
    Retorna:
    numpy.ndarray: Kernel gaussiano 2D.
    """
    meio = tamanho // 2
    kernel = np.zeros((tamanho, tamanho), dtype=np.float32)

    for y in range(-meio, meio + 1):
        for x in range(-meio, meio + 1):
            kernel[y + meio, x + meio] = np.exp(-(x**2 + y**2) / (2*sigma**2))
    return kernel/np.sum(kernel)

def convolucao(img, kernel):
    """
    Aplica a convolução de um kernel em uma imagem.
    
    Parâmetros:
    img (numpy.ndarray): Imagem de entrada.
    kernel (numpy.ndarray): Kernel a ser aplicado.
    
    Retorna:
    numpy.ndarray: Imagem resultante da convolução.
    """
    altura, largura = img.shape
    k_y, k_x = kernel.shape
    pad_y = k_y // 2
    pad_x = k_x // 2

    img_padded = np.pad(img, ((pad_y, pad_y), (pad_x, pad_x)), mode='constant', constant_values=0)
    resultado = np.zeros_like(img, dtype=np.float32)

    for y in range(altura):
        for x in range(largura):
            roi = img_padded[y:y + k_y, x:x + k_x]
            resultado[y, x] = np.sum(roi * kernel)

    return np.clip(resultado, 0, 255).astype(np.uint8)

def blur_gaussiano(img, tamanho = 0.7, sigma = 1.0):
    """
    Aplica um desfoque gaussiano em uma imagem. Usando as duas funções definidas anteriormente.
    
    Parâmetros:
    img (numpy.ndarray): Imagem de entrada.
    tamanho (int): Tamanho do kernel gaussiano (deve ser ímpar).
    sigma (float): Desvio padrão da distribuição gaussiana.
    
    Retorna:
    numpy.ndarray: Imagem resultante do desfoque gaussiano.
    """
    kernel = kernel_gaussiano(tamanho, sigma)
    return convolucao(img, kernel)


def threshold(img, limiar, max_val):
    """
    Aplica uma limiarização em uma imagem.
    
    Parâmetros:
    img (numpy.ndarray): Imagem de entrada.
    limiar (int): Valor do limiar.
    max_val (int): Valor máximo a ser atribuído aos pixels acima do limiar.
    
    Retorna:
    numpy.ndarray: Imagem resultante da limiarização.
    """
    resultado = np.zeros_like(img, dtype=np.uint8)
    resultado[img >= limiar] = max_val
    return resultado

def threshold_inv(img, limiar, max_val):
    """
    Aplica uma limiarização inversa em uma imagem.
    
    Parâmetros:
    img (numpy.ndarray): Imagem de entrada.
    limiar (int): Valor do limiar.
    max_val (int): Valor máximo a ser atribuído aos pixels acima do limiar.
    
    Retorna:
    numpy.ndarray: Imagem resultante da limiarização inversa.
    """
    resultado = np.zeros_like(img, dtype=np.uint8)
    resultado[img <= limiar] = max_val
    return resultado

def bitwise_and(img, mask=None):
    """
    Aplica a operação bitwise AND entre uma imagem e uma máscara.
    
    Parâmetros:
    img (numpy.ndarray): Imagem de entrada.
    mask (numpy.ndarray, opcional): Máscara a ser aplicada. Se None, retorna a imagem original.
    
    Retorna:
    numpy.ndarray: Imagem resultante da operação bitwise AND.
    """
    saida = np.zeros_like(img, dtype=np.uint8)
    saida[mask != 0] = img[mask != 0]
    return saida

img = cv2.imread('cbf.png')
cinza = bgr_to_gray(img)
suave = blur_gaussiano(cinza, 7, 1.0)

binarizada = threshold(suave, 160, 255)
binarizada_inv = threshold_inv(suave, 160, 255)

recorte = bitwise_and(cinza, binarizada_inv)

linha1 = np.hstack([suave, binarizada])
linha2 = np.hstack([binarizada_inv, recorte])
resultado = np.vstack([linha1, linha2])

cv2.imshow("Binarização da imagem", resultado)
cv2.waitKey(0)