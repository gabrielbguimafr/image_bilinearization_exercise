Este repositório tem como objetivo a entrega de um exercício do curso online da bairesdev de ML e Deeplearning. Nesse exercício refizemos o processo de bilinearização de uma imagem em python recriando manualmente as funções existentes no pacote OpenCV do Python
Funções recriadas:
  - cv2.cvtColor(img, cv2.COLOR_BGR2GREY): Onde transformamos a imagem que está em bgr e colorida para tons de cinza.
  - cv2.GaussianBlur(): Geramos um filtro gaussiano 2D ajustando a distribuição e entregando um kernel normalizado na distribuição gaussiana. Após isso aplicamos uma convolução para gerar o desfoque da imagem e a acentuação das bordas, dessa forma destancando a forma.
  - cv2threshold(): Limiarizando a imagem para que ela saia de tons de cinza para preto e branco e logo usamos o inverso para trocar a posição do preto e do branco
Por último aplicamosa uma operação bitwise AND com máscara para preservar apenas as regiões de interesse indicadas pela máscara binária, anulando os pixels fora dessas regiões.
