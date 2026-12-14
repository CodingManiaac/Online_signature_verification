import { MongoClient, Db, Collection } from 'mongodb';
import { RawSignature } from '@/types/signature';

const DATABASE_NAME = 'OnlineSignatureVerification';

let client: MongoClient | null = null;
let clientPromise: Promise<MongoClient> | null = null;

declare global {
  // Global declaration to preserve cached MongoClient across Next.js module reloads in development
  var _mongoClientPromise: Promise<MongoClient> | undefined;
}

/**
 * Lazily obtains or initializes the MongoClient connection promise
 */
export function getMongoClientPromise(): Promise<MongoClient> {
  const uri = process.env.MONGODB_URI;
  if (!uri) {
    throw new Error('MONGODB_URI is not defined in environment variables (.env.local)');
  }

  if (process.env.NODE_ENV === 'development') {
    if (!global._mongoClientPromise) {
      client = new MongoClient(uri, {});
      global._mongoClientPromise = client.connect().catch((err) => {
        global._mongoClientPromise = undefined;
        throw err;
      });
    }
    return global._mongoClientPromise;
  }

  if (!clientPromise) {
    client = new MongoClient(uri, {});
    clientPromise = client.connect().catch((err) => {
      clientPromise = null;
      throw err;
    });
  }
  return clientPromise;
}

/**
 * Helper to obtain the primary OnlineSignatureVerification database instance
 */
export async function getDatabase(): Promise<Db> {
  const promise = getMongoClientPromise();
  const client = await promise;
  return client.db(DATABASE_NAME);
}

/**
 * Helper to obtain the signatures collection with initialized indexes
 */
export async function getSignaturesCollection(): Promise<Collection<RawSignature>> {
  const db = await getDatabase();
  const collection = db.collection<RawSignature>('signatures');

  // Ensure unique index on signatureId and query index on userId
  try {
    await collection.createIndex({ signatureId: 1 }, { unique: true });
    await collection.createIndex({ userId: 1 });
  } catch (error) {
    // Indexes may already exist or fail gracefully without breaking query execution
  }

  return collection;
}

/**
 * Helper to obtain the users collection placeholder
 */
export async function getUsersCollection(): Promise<Collection> {
  const db = await getDatabase();
  return db.collection('users');
}
