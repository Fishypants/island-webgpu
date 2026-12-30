// ---------------------------------------------------------------------------
// Loads WGSL shader files and resolves include lines.
// A line of the form
//	// #include lib/noise.wgsl
// is replaced by the contents of that file (paths are relative to shared/shaders/).
// Each file is included at most once per shader, so shared files can include
// each other freely. Files are fetched with caching disabled, so shader edits
// always show up on reload.
//
// Usage:
//	const code = await loadShaderSource( 'sky/placeholder_scene.wgsl' );
// ---------------------------------------------------------------------------

const SHADER_ROOT = new URL( '../shaders/', import.meta.url );
const INCLUDE_PATTERN = /^\s*\/\/\s*#include\s+(\S+)\s*$/;

export async function loadShaderSource( path ) {
	const included = new Set();

	// fetches one file and expands its include lines (recursively)
	async function expand( file_path ) {
		if ( included.has( file_path ) ) {
			return `// (already included: ${ file_path })`;
		}
		included.add( file_path );
		const response = await fetch( new URL( file_path, SHADER_ROOT ), { cache: 'no-cache' } );
		if ( !response.ok ) {
			throw new Error( `Could not load shader file '${ file_path }' (HTTP ${ response.status })` );
		}
		const text = await response.text();
		const output = [];
		for ( const line of text.split( '\n' ) ) {
			const match = line.match( INCLUDE_PATTERN );
			if ( match ) {
				output.push( await expand( match[ 1 ] ) );
			} else {
				output.push( line );
			}
		}
		return output.join( '\n' );
	}

	return expand( path );
}
