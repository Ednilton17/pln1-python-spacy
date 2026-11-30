import pandas as pd
import spacy
import string
from spacy.lang.pt.stop_words import STOP_WORDS

pln = spacy.load('pt_core_news_sm')

pontuacoes = string.punctuation
stop_words = STOP_WORDS

base_de_dados = pd.read_csv('base_treinamento.txt')

def preprocessamento(texto):
    documento = pln(texto.lower())
    lista = []
    for token in documento:
        lista.append(token.lemma_)

    lista = [palavra for palavra in lista if palavra not in stop_words and palavra not in pontuacoes]
    lista = ' '.join([str(elemento) for elemento in lista if not elemento.isdigit()])
    return lista

base_de_dados['texto'] = base_de_dados['texto'].apply(preprocessamento)

base_de_dados_final = []

for texto, emocao in zip(base_de_dados['texto'], base_de_dados['emocao']):
    if emocao == 'alegria':
        dic = ({'ALEGRIA': True, 'MEDO': False})
    elif emocao == 'medo':
        dic = ({'ALEGRIA':False, 'MEDO': True})

    base_de_dados_final.append([texto, dic.copy()])

print(base_de_dados_final)

print(len(base_de_dados_final))
print(base_de_dados_final[0])
print(base_de_dados_final[0][0])
print(base_de_dados_final[0][1])

print(base_de_dados_final[112])
print(base_de_dados_final[112][0])
print(base_de_dados_final[112][1])



