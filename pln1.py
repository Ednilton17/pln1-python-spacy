import spacy
import nltk

from spacy.lang.pt.stop_words import STOP_WORDS


nltk.download("rspl")
print(spacy.__version__)

pln=spacy.load("pt_core_news_sm")
print(pln)

documento = pln("Estou aprendendo processamento de linguagem natural. curso em Nilópolis")  

stemmer = nltk.stem.RSLPStemmer()
#Lematização e Stemização
for token in documento:
    print(token.text, token.pos_, token.lemma_, stemmer.stem(token.text))

for token in documento:
    if token.pos_ == "PROPN":
        print(token.text)

#NER-Named-Entity Recognition
for entidade in documento.ents:
    print("Entidade:", entidade.text, entidade.label_)

#Imprimindo todas as stop_words do Português
print(STOP_WORDS)
print("Quantas STOP WORDS TEMOS NO Português:",len(STOP_WORDS))
#Para entender emoções de um texto devemos remover as STOP WORDS

print("A palavra ir é uma STOP WORD:",pln.vocab['ir'].is_stop)
print("A palavra caminhar é uma STOP WORD:",pln.vocab['caminhar'].is_stop)

#Extraindo STOP WORDS de um documento com tokens
for token in documento:
    if not pln.vocab[token.text].is_stop:
        print(token.text)

documento2 = pln('Reserva de uma mesa para o restaurante e de um taxi para o hotel')

tarefas = documento2[3], documento2[10]
locais = documento2[6], documento2[13]

print(tarefas)
print(locais)

for local in locais:
    print('-----', local)
    for objeto in local.ancestors:
        print(objeto)

print('-----------------------------')

for local in locais:
    for objeto in local.ancestors:
        if objeto in tarefas:
            print('Reserva de {} é para o {}'.format(objeto, local))
            break

from spacy import displacy
print('-------------------------------------------------------------------------')
print('Obtendo ações de forma manual')
print('-------------------------------------------------------------------------')
#displacy.serve(documento2, style='dep')
#displacy.render(documento2, style='dep', jupyter=True, options={'distance':90})

documento2 = pln('Que locais podemos visitar em Curitiba e para ficar em Guarulhos?')

lugares = documento2[5], documento2[10]
acoes = documento2[3], documento2[8]

for local in lugares:
    for acao in local.ancestors:
        if acao in acoes:
            print('{} para {}'.format(local, acao))
            break

#displacy.serve(documento2, style='dep')
print('-------------------------------------------------------------------------')
print('Descobrindo Locais por ents')
print('-------------------------------------------------------------------------')
documento2 = pln('Que locais podemos visitar em Curitiba e para ficar em Guarulhos e morar no Rio de Janeiro?')
location_names = []
for local in documento2.ents:
    if local.label_ in ['GPE', 'LOC']:
        location_names.append(local)
        for token in local:
            for acao in token.ancestors:
                print('{} para {}'.format(local, acao))
                break
            break

print('Location Names:', location_names)

p1 = pln('Olá')
p2 = pln('Oi')
p3 = pln('Ou')

print(p1.similarity(p2))
print(p2.similarity(p1))
print(p1.similarity(p3))
print(p2.similarity(p3))

texto1 = pln('Quando será lançado o novo filme?')
texto2 = pln('O novo filme será lançado mês que vem')
texto3 = pln('Qual a cor do carro?')

print(texto1.similarity(texto2))
print(texto1.similarity(texto3))

texto = pln('gato cachorro cavalo pessoa')

for texto1 in texto:
    #print('------', texto1)
    for texto2 in texto:
        #print(texto2)
        similaridade = int(texto1.similarity(texto2) * 100)
        print('{} é {} Similar a {}'.format(texto1, similaridade, texto2))




