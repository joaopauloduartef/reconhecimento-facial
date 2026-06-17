# Sistema de Verificação de Identidade e Reconhecimento Facial

Este projeto implementa um pipeline completo de visão computacional para o reconhecimento e a verificação de identidades a partir de imagens faciais, utilizando redes neurais e algoritmos de agrupamento geométrico.

## Arquitetura do Sistema e Algoritmos

O sistema foi desenhado para ser modular e altamente preciso, dividido nas seguintes etapas lógicas:

1. **Extração de Características (Embeddings):** Utilização do framework **PyTorch** para processar as imagens de entrada e extrair vetores densos (embeddings) que representam as características faciais únicas e invariantes de cada indivíduo.
2. **Cálculo de Distância e Agrupamento:** O motor de busca e classificação utiliza o algoritmo K-Nearest Neighbors (`NearestNeighbors` do scikit-learn) para calcular as métricas de distância entre o rosto testado e a base de dados de identidades conhecidas.
3. **Verificação por Votação de Clusters:** A tomada de decisão final não depende de um único ponto. A identidade é confirmada através de um sistema de votação baseado na proximidade dos clusters. 
    * A distância base para cálculo geométrico no espaço vetorial é de **0.5**.
    * A identidade apenas é validada com sucesso se a distância calculada for inferior ao limiar estrito de verificação de **0.6**, garantindo alta precisão e evitando falsos positivos.

