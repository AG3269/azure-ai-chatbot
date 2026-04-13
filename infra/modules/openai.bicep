// ============================================================
// modules/openai.bicep
// Deploys an Azure OpenAI account and one model deployment.
// The API key is stored in Key Vault so the app can retrieve
// it at runtime without hard-coding credentials.
// ============================================================
param baseName string
param location string
param modelName string
param modelVersion string
param capacity int
param keyVaultName string
param tags object

// Reference to pre-existing Key Vault (created in keyvault.bicep)
resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' existing = {
  name: keyVaultName
}

// Azure OpenAI cognitive services account
resource openAiAccount 'Microsoft.CognitiveServices/accounts@2023-10-01-preview' = {
  name: 'oai-${baseName}'
  location: location
  tags: tags
  kind: 'OpenAI'
  sku: {
    name: 'S0' // Standard tier — supports deployments and embeddings
  }
  properties: {
    customSubDomainName: 'oai-${baseName}'
    publicNetworkAccess: 'enabled'
  }
}

// Model deployment — e.g. gpt-5.2-chat, gpt-4o, etc.
resource modelDeployment 'Microsoft.CognitiveServices/accounts/deployments@2023-10-01-preview' = {
  parent: openAiAccount
  name: modelName
  sku: {
    name: 'GlobalStandard'
    capacity: capacity // Tokens-per-minute in thousands
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: modelName
      version: modelVersion
    }
  }
}

// Embedding model deployment — always deployed alongside the chat model
resource embeddingDeployment 'Microsoft.CognitiveServices/accounts/deployments@2023-10-01-preview' = {
  parent: openAiAccount
  name: 'text-embedding-3-large'
  dependsOn: [modelDeployment] // deployments must be created sequentially
  sku: {
    name: 'Standard'
    capacity: 50
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: 'text-embedding-3-large'
      version: '1'
    }
  }
}

// Store the primary API key as a Key Vault secret
// The app reads this at startup via DefaultAzureCredential + SecretClient
resource openAiKeySecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: keyVault
  name: 'openai-api-key'
  properties: {
    value: openAiAccount.listKeys().key1
  }
}

// --------------- Outputs ------------------------------------
output accountId string = openAiAccount.id
output endpoint string = openAiAccount.properties.endpoint
output deploymentName string = modelDeployment.name
