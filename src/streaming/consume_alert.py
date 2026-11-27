from confluent_kafka import Consumer, KafkaError
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import json

# 1. Configuration du Consommateur Kafka
conf = {
    'bootstrap.servers': 'localhost:9092',
    'group.id': 'mediguard_rag_consumer', # Nouveau groupe pour tout lire depuis le début
    'auto.offset.reset': 'earliest'       # Lit les anciens messages non consommés
}
consumer = Consumer(conf)
consumer.subscribe(['vital_alerts'])

# 2. Connexion à Qdrant et chargement du modèle IA
client = QdrantClient(url="http://localhost:6333")
model = SentenceTransformer("BAAI/bge-m3") # Déjà en cache sur ton PC
COLLECTION_NAME = "mediguard_knowledge"

print("👂 Le système écoute les alertes Kafka en temps réel...")
print("   (Appuie sur Ctrl+C pour arrêter)\n")

try:
    while True:
        msg = consumer.poll(1.0) # Attend 1 seconde un nouveau message

        if msg is None:
            continue
        if msg.error():
            if msg.error().code() == KafkaError._PARTITION_EOF:
                continue
            else:
                print(f"❌ Erreur Kafka : {msg.error()}")
                break

        # 3. Réception de l'alerte
        alert = json.loads(msg.value().decode('utf-8'))
        alert_type = alert['alert_type']
        patient_id = alert['patient_id']
        
        print(f"🚨 ALERTE REÇUE ! Patient {patient_id} - Type : {alert_type}")
        
        # 4. Interrogation automatique du RAG (Qdrant)
        query_text = f"Protocole médical et prise en charge pour {alert_type.replace('_', ' ').lower()}"
        print(f"   🔍 Recherche du protocole HAS pour : '{query_text}'...")
        
        query_vector = model.encode(query_text).tolist()
        
        try:
            search_result = client.query_points(collection_name=COLLECTION_NAME, query=query_vector, limit=1)
            hits = search_result.points
        except AttributeError:
            hits = client.search(collection_name=COLLECTION_NAME, query_vector=query_vector, limit=1)

        # 5. Affichage de la recommandation médicale
        if hits:
            best_match = hits[0]
            content = best_match.payload.get('content', '')
            score = best_match.score if hasattr(best_match, 'score') else 1.0
            
            print(f"\n📖 RECOMMANDATION HAS (Score de confiance : {score:.2f}) :")
            # On affiche les 200 premiers caractères du protocole
            print(f"   {content[:200]}...")
            print("-" * 60)
        else:
            print("   ⚠️ Aucun protocole trouvé dans la base de connaissances.")

except KeyboardInterrupt:
    pass
finally:
    consumer.close()
    print("\n🛑 Écoute arrêtée.")