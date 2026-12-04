from transformers import pipeline


class Analyzer:
    def __init__(self):
        self.classifier = pipeline('zero-shot-classification', 'typeform/distilbert-base-uncased-mnli')

    def sentiment_analysis(self, text):
        labels = ['finance', 'health', 'sport']

        result = self.classifier(text, candidate_labels=labels)

        return result

def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis('Fitness activity is good for our body')
    print(sentiment)

if __name__ == '__main__':
    main()
