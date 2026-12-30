// ---------------------------------------------------------------------------
// Saving and loading editor assets (materials, plants, rocks) as JSON.
//	Save:    with the project's local server (serve.ps1), writes straight into assets/<type>/.
//	         Without it (e.g. a copy on a plain web host), downloads the file instead.
//	Load:    opens a JSON file picked by the user.
//	Library: asks the local server for the .json files in assets/<type>/; without it, reads
//	         assets/<type>/index.json (which the server keeps up to date on every save).
//
// Usage:
//	const result = await saveAsset( 'materials', 'sand.json', material, false );
//	// result: 'saved', 'exists' (call again with overwrite = true to replace it) or 'downloaded'
//	const material = await openJsonFile();
//	const files = await listLibrary( 'materials' );
//	const material = await loadLibraryFile( 'materials', 'sand.json' );
// ---------------------------------------------------------------------------

const ASSET_ROOT = new URL( '../../assets/', import.meta.url );
const API_ROOT = new URL( '../../api/', import.meta.url );

// Saves an asset into the project through the local server; falls back to a download.
export async function saveAsset( asset_type, file_name, data, overwrite ) {
	const url = new URL( 'save', API_ROOT );
	url.searchParams.set( 'type', asset_type );
	url.searchParams.set( 'name', file_name );
	if ( overwrite ) {
		url.searchParams.set( 'overwrite', '1' );
	}
	try {
		const response = await fetch( url, { method: 'POST', body: JSON.stringify( data, null, '\t' ), headers: { 'Content-Type': 'application/json' } } );
		if ( response.status === 409 ) {
			return 'exists';
		}
		if ( response.ok ) {
			return 'saved';
		}
	} catch ( error ) {
		// no server that understands saving: fall through to the download
	}
	downloadJson( file_name, data );
	return 'downloaded';
}

export function downloadJson( file_name, data ) {
	const text = JSON.stringify( data, null, '\t' );
	const blob = new Blob( [ text ], { type: 'application/json' } );
	const link = document.createElement( 'a' );
	link.href = URL.createObjectURL( blob );
	link.download = file_name;
	link.click();
	setTimeout( () => URL.revokeObjectURL( link.href ), 1000 );
}

// Lets the user pick a .json file; resolves with the parsed data, or null if cancelled.
export function openJsonFile() {
	return new Promise( ( resolve, reject ) => {
		const input = document.createElement( 'input' );
		input.type = 'file';
		input.accept = '.json,application/json';
		input.addEventListener( 'change', async () => {
			const file = input.files[ 0 ];
			if ( !file ) {
				resolve( null );
				return;
			}
			try {
				resolve( JSON.parse( await file.text() ) );
			} catch ( error ) {
				reject( new Error( `Could not read ${ file.name }: ${ error.message }` ) );
			}
		} );
		input.click();
	} );
}

// The asset files in assets/<asset_type>/: from the local server if it can list folders,
// otherwise from assets/<asset_type>/index.json (empty if neither works).
export async function listLibrary( asset_type ) {
	try {
		const url = new URL( 'list', API_ROOT );
		url.searchParams.set( 'type', asset_type );
		const response = await fetch( url, { cache: 'no-cache' } );
		if ( response.ok ) {
			return await response.json();
		}
	} catch ( error ) {
		// no listing server: use the index file below
	}
	const response = await fetch( new URL( `${ asset_type }/index.json`, ASSET_ROOT ), { cache: 'no-cache' } );
	if ( !response.ok ) {
		return [];
	}
	return response.json();
}

export async function loadLibraryFile( asset_type, file_name ) {
	const response = await fetch( new URL( `${ asset_type }/${ file_name }`, ASSET_ROOT ), { cache: 'no-cache' } );
	if ( !response.ok ) {
		throw new Error( `Could not load ${ asset_type }/${ file_name } (HTTP ${ response.status })` );
	}
	return response.json();
}

// A safe file name from an asset name: 'Wet Sand!' -> 'wet_sand.json'.
export function assetFileName( name ) {
	const base = String( name ).toLowerCase().replace( /[^a-z0-9]+/g, '_' ).replace( /^_+|_+$/g, '' );
	return ( base || 'untitled' ) + '.json';
}
