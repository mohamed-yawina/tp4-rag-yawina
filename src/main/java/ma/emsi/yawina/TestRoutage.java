package ma.emsi.yawina;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.bgesmallenv15.BgeSmallEnV15EmbeddingModel;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.service.AiServices;

import java.util.Scanner;

import java.util.Map;

import java.util.List;

public class TestRoutage {

    private static InMemoryEmbeddingStore<TextSegment> creerEmbeddingStore(
            String nomDocument, EmbeddingModel embeddingModel) {

        ApacheTikaDocumentParser parser = new ApacheTikaDocumentParser();

        Document document = ClassPathDocumentLoader.loadDocument(
                nomDocument, parser);

        DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);

        List<TextSegment> segments = splitter.split(document);

        List<Embedding> embeddings = embeddingModel.embedAll(segments).content();

        InMemoryEmbeddingStore<TextSegment> embeddingStore =
                new InMemoryEmbeddingStore<>();

        embeddingStore.addAll(embeddings, segments);

        System.out.println("Document : " + nomDocument);
        System.out.println("Nombre de segments : " + segments.size());
        System.out.println("Nombre d'embeddings : " + embeddings.size());

        return embeddingStore;
    }

    private static ContentRetriever creerContentRetriever(
            InMemoryEmbeddingStore<TextSegment> embeddingStore,
            EmbeddingModel embeddingModel) {

        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();
    }

    public static void main(String[] args) {

        ChatModel model = GoogleGenAiChatModel.builder()
                .apiKey(System.getenv("GEMINI_KEY"))
                .modelName("gemini-3.5-flash-lite")
                .logRequests(true)
                .logResponses(true)
                .build();

        EmbeddingModel embeddingModel = new BgeSmallEnV15EmbeddingModel();

        InMemoryEmbeddingStore<TextSegment> ragStore =
                creerEmbeddingStore("rag.pdf", embeddingModel);

        InMemoryEmbeddingStore<TextSegment> emsiStore =
                creerEmbeddingStore("Brochure-EMSI.pdf", embeddingModel);

        System.out.println("Les deux documents sont indexes.");

        ContentRetriever ragRetriever =
                creerContentRetriever(ragStore, embeddingModel);

        ContentRetriever emsiRetriever =
                creerContentRetriever(emsiStore, embeddingModel);

        Map<ContentRetriever, String> descriptions = Map.of(
                ragRetriever,
                "Support de cours sur le RAG, le fine-tuning et les modèles de langage.",

                emsiRetriever,
                "Brochure de l'EMSI : formations, filières, admissions et présentation de l'école."
        );

        QueryRouter queryRouter =
                new LanguageModelQueryRouter(model, descriptions);

        RetrievalAugmentor retrievalAugmentor =
                DefaultRetrievalAugmentor.builder()
                        .queryRouter(queryRouter)
                        .build();

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .retrievalAugmentor(retrievalAugmentor)
                .build();

        Scanner scanner = new Scanner(System.in);

        while (true) {
            System.out.print("\nVotre question : ");
            String question = scanner.nextLine();

            if (question.equalsIgnoreCase("exit")) {
                break;
            }

            String reponse = assistant.chat(question);
            System.out.println("Reponse : " + reponse);
        }

        scanner.close();

        System.out.println("QueryRouter cree avec succes.");

        System.out.println("Les deux ContentRetrievers sont crees.");
    }
}