import spacy
import string

from spacy.lang.pt.stop_words import STOP_WORDS
from spacy.lang import punctuation

pln=spacy.load("pt_core_news_sm")

pontuacoes = string.punctuation
stop_words = STOP_WORDS

print(stop_words)
print(pontuacoes)

print(len(stop_words))
print(len(pontuacoes))

def preprocessamento(texto):
    documento = pln(texto.lower())
    lista = []
    for token in documento:
        lista.append(token.lemma_)

    lista = [palavra for palavra in lista if palavra not in stop_words and palavra not in pontuacoes]
    lista = ' '.join([str(elemento) for elemento in lista if not elemento.isdigit()])
    return lista

teste = preprocessamento('Estou aprendendo 1 10 23 processamento de linguagem natural Curso no Rio de Janeiro')

print(teste)