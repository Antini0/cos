import streamlit as st
import pandas as pd
import time
import matplotlib as plt
import os
from transformers import pipeline

st.set_page_config(page_title="Mini NLP Lab — EN→DE", page_icon="🗣️", layout="centered")


@st.cache_resource(show_spinner=False)
def get_sentiment_pipeline():
    return pipeline("sentiment-analysis")

@st.cache_resource(show_spinner=False)
def get_en_de_translator():
    return pipeline("translation_en_to_de", model="Helsinki-NLP/opus-mt-en-de")

st.success('Gratulacje! Z powodzeniem uruchomiłeś aplikację')
# streamlit jest wykorzystywany do tworzenia aplikacji
# z tego powodu dobrą praktyką jest informowanie użytkownika o postępie, błędach, etc.

# Inne przykłady do wypróbowania:
# st.balloons() # animowane balony ;)
# st.error('Błąd!') # wyświetla informację o błędzie
# st.warning('Ostrzeżenie, działa, ale chyba tak sobie...')
# st.info('Informacja...')
# st.success('Udało się!')

# st.spinner()
# with st.spinner(text='Pracuję...'):
    # time.sleep(2)
    # st.success('Done')
# możemy dzięki temu "ukryć" późniejsze ładowanie aplikacji

st.title('Lab05. Streamlit')
# title, jak sama nazwa wskazuje, używamy do wyświetlenia tytułu naszej aplikacji

st.header('Wprowadzenie do zajęć')
# header to jeden z podtytułów wykorzystywnaych w Streamlit

st.subheader('O Streamlit')
# subheader to jeden z podtytułów wykorzystywnaych w Streamlit

st.text('To przykładowa aplikacja z wykorzystaniem Streamlit')
# text używamy do wyświetlenia dowolnego tekstu. Można korzystać z polskich znaków.

st.write('Streamlit jest biblioteką pozwalającą na uruchomienie modeli uczenia maszynowego.')
# write używamy również do wyświetlenia tekstu, różnica polega na formatowaniu.

st.code("st.write()", language='python')
# code może nam się czasami przydać, jeżeli chcielibyśmy pokazać np. klientowi fragment kodu, który wykorzystujemy w aplikacji

with st.echo():
    st.write("Echo")
# możemy też to zrobić prościej używając echo - pokazujemy kod i równocześnie go wykonujemy

df = pd.read_csv("DSP_4.csv", sep = ';')
st.dataframe(df)
# musimy tylko pamiętać o właściwym określeniu separatora (w tym wypadku to średnik)
# masz problem z otworzeniem pliku? sprawdź w jakim katalogu pracujesz i dodaj tam plik (albo co bardziej korzystne - zmień katalog pracy)
# os.getcwd() # pokaż bieżący katalog
# os.chdir("") # zmiana katalogu

st.header('Przetwarzanie języka naturalnego')


# --- UI ---
st.title('🗣️ Mini NLP Lab — Analiza nastroju i tłumaczenie')
st.caption("Wpisz tekst po angielsku i wybierz tryb działania. Kliknij **Uruchom**.")
st.image(
    "https://raw.githubusercontent.com/streamlit/brand/master/logos/brandmark/streamlit-mark-color.png",
    width=60,
)


st.sidebar.header("Ustawienia") 
option = st.sidebar.selectbox(
     "Wybierz tryb",
    [ 
        "Wydźwięk emocjonalny tekstu (eng)", 
        "Tłumaczenie EN → DE", 
    ],
)

st.subheader("Wejście") 
user_text = st.text_area("Wpisz tekst tutaj:", height=150,
placeholder="Type your English sentence here...")

run = st.button("Uruchom") 

st.subheader("Wynik")

if run:
    if not user_text.strip():
        st.error("✍️ Najpierw wpisz tekst do przetworzenia.")
    else:
        try:
            with st.spinner("⏳ Ładuję model i przetwarzam..."):
                if option == "Wydźwięk emocjonalny tekstu (eng)":
                    clf = get_sentiment_pipeline()
                    result = clf(user_text)
                    st.success("Analiza nastroju gotowa!")
                    st.write("**Wynik analizy nastroju:**")
                    st.json(result)

                elif option == "Tłumaczenie EN → DE":
                    translator = get_en_de_translator()
                    out = translator(user_text, max_length=512)  
                    translation = out[0]["translation_text"]
                    st.success("Tłumaczenie gotowe!")
                    st.write("**Tłumaczenie (DE):**")
                    st.markdown(f"> {translation}")

        except Exception as e:
            st.error(f"❌ Wystąpił błąd podczas przetwarzania: {e}")





st.subheader('Zadanie do wykonania')
st.write('Wykorzystaj Huggin Face do stworzenia swojej własnej aplikacji tłumaczącej tekst z języka angielskiego na język niemiecki. Zmodyfikuj powyższy kod dodając do niego kolejną opcję, tj. tłumaczenie tekstu. Informacje potrzebne do zmodyfikowania kodu znajdziesz na stronie Huggin Face - https://huggingface.co/docs/transformers/index')
st.write('🐞 Dodaj właściwy tytuł do swojej aplikacji, może jakieś grafiki?')
st.write('🐞 Dodaj krótką instrukcję i napisz do czego służy aplikacja')
st.write('🐞 Wpłyń na user experience, dodaj informacje o ładowaniu, sukcesie, błędzie, itd.')
st.write('🐞 Na końcu umieść swój numer indeksu')
st.write('🐞 Stwórz nowe repozytorium na GitHub, dodaj do niego swoją aplikację, plik z wymaganiami (requirements.txt)')
st.write('🐞 Udostępnij stworzoną przez siebie aplikację (https://share.streamlit.io) a link prześlij do prowadzącego')

st.divider()
st.caption("s27366")
