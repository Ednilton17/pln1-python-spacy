import spacy

modelo_carregado = spacy.load('modelo')


def preprocessamento(texto):
    documento = modelo_carregado(texto.lower())
    lista = [
        token.lemma_
        for token in documento
        if not token.is_stop
        and not token.is_punct
        and not token.is_space
        and not token.is_digit
    ]
    return ' '.join(lista)

texto_positivo = 'eu adoro a cor dos seus olhos'
texto_negativo = 'estou com medo dele'

texto_positivo = preprocessamento(texto_positivo)
texto_negativo = preprocessamento(texto_negativo)

previsao = modelo_carregado(texto_positivo)

print(previsao.cats)

previsao = modelo_carregado(texto_negativo)
print(previsao.cats)


