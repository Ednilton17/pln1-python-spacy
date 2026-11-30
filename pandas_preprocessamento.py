import pandas as pd
import spacy
import string
from spacy.lang.pt.stop_words import STOP_WORDS

pln = spacy.load('pt_core_news_sm')

pontuacoes = string.punctuation
stop_words = STOP_WORDS

base_de_dados = pd.read_csv('base_teste.txt')

def preprocessamento(texto):
    documento = pln(texto.lower())
    lista = []
    for token in documento:
        lista.append(token.lemma_)

    lista = [palavra for palavra in lista if palavra not in stop_words and palavra not in pontuacoes]
    lista = ' '.join([str(elemento) for elemento in lista if not elemento.isdigit()])
    return lista

base_de_dados = base_de_dados['texto'].apply(preprocessamento)

print(base_de_dados)
