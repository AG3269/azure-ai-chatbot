// ============================================================
// modules/search.bicep
// Deploys Azure AI Search with semantic search enabled.
// The admin key is stored in Key Vault for runtime retrieval.
// ============================================================
param baseName string
param location string
param sku string
param keyVaultName string
param tags object

// Reference to pre-existing Key Vault
resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' existing = {
  name: keyVaultName
}

// Azure AI Search service
resource searchService 'Microsoft.Search/searchServices@2023-11-01' = {
  name: 'srch-${baseName}'
  location: location
  tags: tags
  sku: {
    name: sku // basic | standard | standard2
  }
  properties: {
    replicaCount: 1
    partitionCount: 1
    // Enable semantic search (standard tier allows full semantic ranking)
    semanticSearch: 'standard'
    publicNetworkAccess: 'enabled'
  }
}

// Store admin key in Key Vault — used by the Python app for index management
resource searchAdminKeySecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: keyVault
  name: 'search-admin-key'
  properties: {
    value: searchService.listAdminKeys().primaryKey
  }
}

// Derived index name — can be overridden after deployment
var indexName = '${baseName}-knowledge-index'

// --------------- Outputs ------------------------------------
output serviceId string = searchService.id
output endpoint string = 'https://${searchService.name}.search.windows.net'
output indexName string = indexName
