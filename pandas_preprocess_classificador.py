import pandas as pd
import spacy
from spacy.training import Example
import random
import matplotlib.pyplot as plt
import numpy as np

pln = spacy.load('pt_core_news_sm')

base_de_dados = pd.read_csv('base_treinamento.txt')

def preprocessamento(texto):
    documento = pln(texto.lower())
    lista = [
        token.lemma_
        for token in documento
        if not token.is_stop
        and not token.is_punct
        and not token.is_space
        and not token.is_digit
    ]
    return ' '.join(lista)

base_de_dados['texto'] = base_de_dados['texto'].apply(preprocessamento)

base_de_dados_final = []

for texto, emocao in zip(base_de_dados['texto'], base_de_dados['emocao']):
    if emocao == 'alegria':
        dic = ({'ALEGRIA': 1.0, 'MEDO': 0.0})
    elif emocao == 'medo':
        dic = ({'ALEGRIA':0.0, 'MEDO': 1.0})
    else:
        continue

    base_de_dados_final.append((texto, dic))

modelo = spacy.blank('pt')
categorias = modelo.add_pipe('textcat')
categorias.add_label('ALEGRIA')
categorias.add_label('MEDO')

historico = []

modelo.initialize()

for epoca in range(1000):
    random.shuffle(base_de_dados_final)
    losses = {}
    for batch in spacy.util.minibatch(base_de_dados_final, size=30):
        examples = [
            Example.from_dict(
                modelo.make_doc(texto),
                {'cats':entidades}
            )
            for texto, entidades in batch
        ]
        modelo.update(examples=examples, losses=losses)
    if epoca % 100 == 0:
        print(f'Época {epoca}: {losses}')
        historico.append(losses.copy())

modelo.to_disk('modelo')

historico_loss = []
for i in historico:
    historico_loss.append(i.get('textcat'))

historico_loss = np.array(historico_loss)

plt.plot(range(0,1000,100),historico_loss)
plt.title('Progressão do erro')
plt.xlabel('Épocas')
plt.ylabel('Erro')

plt.show()

texto_teste = "Estou muito feliz com esse acontecimento!"

texto_processado = preprocessamento(texto_teste)

resultado = modelo(texto_processado)


print(resultado.cats)